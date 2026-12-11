"""python -m jammer.train_body --name full --test blokone_the_storm [--no-slow]

Trains the body controller (docs/e3-body.md). Each sequence is a burn-in
from rest (about 4 s, length randomised per batch) followed by a 4 s observed
window. An observer sees only the body coordinates q of the observed window
at 25 Hz plus Gaussian noise -- never u, the features or velocities -- and
must pick out, among the batch, the music of the same 4 s ("now") and of the
following 8 s ("next"). By default the observer is blind to static pose
(the window mean of each coordinate is removed), the "next" target is the
change relative to the observed 4 s, and half of each batch is groups of
present-matched windows: same track, >= 12 s apart, nearly the same "now"
descriptor statistics -- negatives a purely reactive body cannot separate.

Two further terms, on by default: the effort price per frame is
effort * exp(-effort_alpha * level(t)) (moving is cheap when the music is
loud, dear when it is quiet), and a frame-aligned sync head (see sync_loss)
that pays for movement landing on the sound.

--reference full|fast trains the same heads with no body, directly on the
controller's causal inputs over burn-in + window (a ceiling for any body) or
on the fast features of the observed window only (the reactive floor).

Logs one JSON line every --log-every steps to out/e3/<name>.jsonl and
checkpoints to out/e3/ckpt/<name>.pt.
"""

import argparse
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import bodydata as bd
from .body import FAST_LAG, N_COORD, SLOW_EVERY, Body

EMB = 64
SYNC_EMB = 32
SYNC_SHIFTS = [s * d for d in (2, 3, 5, 10, 15, 20, 25, 30) for s in (-1, 1)]  # frames: +-0.04, +-0.06, +-0.1 .. +-0.6 s


class MusicEncoder(nn.Module):
    """[B, T10, 9] descriptor sequence -> unit embedding."""

    def __init__(self, n_in=bd.N_DESC):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_in, 64, 5, stride=2, padding=2), nn.GELU(), nn.Conv1d(64, 64, 5, stride=2, padding=2), nn.GELU()
        )
        self.out = nn.Linear(64 * 10, EMB)

    def forward(self, x):
        h = F.adaptive_avg_pool1d(self.conv(x.transpose(1, 2)), 10)
        return F.normalize(self.out(h.flatten(1)), dim=1)


class Heads(nn.Module):
    """The observer (motion -> two embeddings) and the two music encoders.

    observe: what the observer is given of the noisy 25 Hz motion window --
    "demean" (each coordinate minus its window mean: blind to static pose),
    "velocity" (frame-to-frame differences only) or "raw".
    """

    def __init__(self, n_in=N_COORD, observe="demean", n_fast=12):
        super().__init__()
        self.observe_mode = observe
        # sync head: memoryless per-frame observer, 5-frame causal conv on the music
        self.sync_obs = nn.Sequential(nn.Linear(2 * N_COORD, 64), nn.GELU(), nn.Linear(64, SYNC_EMB))
        self.sync_mus = nn.Sequential(nn.Conv1d(n_fast, 64, bd.SYNC_CTX + 1), nn.GELU(), nn.Conv1d(64, SYNC_EMB, 1))
        self.conv = nn.Sequential(
            nn.Conv1d(n_in, 64, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(64, 64, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(64, 64, 3, stride=2, padding=1),
            nn.GELU(),
        )
        self.fc = nn.Sequential(nn.Linear(64 * 13, 128), nn.GELU())
        self.obs_now, self.obs_next = nn.Linear(128, EMB), nn.Linear(128, EMB)
        self.enc_now, self.enc_next = MusicEncoder(), MusicEncoder()
        self.log_scale = nn.Parameter(torch.full((3,), np.log(10.0)))  # now, next, sync

    def embed(self, x):
        """x[B, T, n_in] -> (now, next) unit embeddings."""
        h = F.adaptive_avg_pool1d(self.conv(x.transpose(1, 2)), 13)
        h = self.fc(h.flatten(1))
        return F.normalize(self.obs_now(h), dim=1), F.normalize(self.obs_next(h), dim=1)

    def observe(self, q_obs, noise, generator=None):
        """q_obs[B, 200, 16] at 50 Hz -> 25 Hz, add noise, embed."""
        x = q_obs[:, ::2]
        if noise > 0:
            x = x + noise * torch.randn(x.shape, generator=generator)
        if self.observe_mode == "demean":
            x = x - x.mean(1, keepdim=True)
        elif self.observe_mode == "velocity":
            x = x[:, 1:] - x[:, :-1]
        return self.embed(x)

    def scales(self):
        return self.log_scale.clamp(max=np.log(50.0)).exp()  # now, next, sync


def reference_input(b, kind):
    """Observer input for the no-body references, at 25 Hz, with the
    controller's availability lags. "fast": lagged fast features of the
    observed window. "full": lagged fast and slow (held) features over
    burn-in + window, i.e. everything the controller is given."""
    fast, slow, burn = b["fast"], b["slow"], b["burn"]
    B, L, nf = fast.shape
    x = torch.cat([fast.new_zeros(B, FAST_LAG, nf), fast[:, : L - FAST_LAG]], 1)
    if kind == "fast":
        x = x[:, burn:]
    else:
        held = torch.cat([torch.zeros_like(slow[:, :1]), slow[:, :-1]], 1).repeat_interleave(SLOW_EVERY, 1)
        x = torch.cat([x, held], 2)
    return x.reshape(B, x.shape[1] // 2, 2, -1).mean(2)


def sync_loss(heads, q_obs, v_obs, sync_fast, noise, exclude=None):
    """Frame-aligned contrastive term at 50 Hz.

    The observer is memoryless: frame t of the window is embedded from
    (q_t minus the window mean, 0.2 q'_t) plus noise, nothing else. The music
    side embeds the fast features the controller receives at that frame
    (those of t - FAST_LAG, with 4 more past frames). A window's score
    against a music sequence is the mean over its 200 frames of the
    per-frame cosine. Negatives: the other windows of the batch, and the
    window's own music shifted by +-0.1 .. +-0.6 s. With no memory in the
    observer, movement that trails the sound by more than the availability
    lag loses to a shifted copy.
    Returns loss, top-1 accuracy, and the fraction of windows whose aligned
    score beats all of their shifted copies."""
    B, m = len(q_obs), bd.SYNC_MARGIN
    x = torch.cat([q_obs - q_obs.mean(1, keepdim=True), 0.2 * v_obs], 2)
    if noise > 0:
        x = x + noise * torch.randn_like(x)
    M = F.normalize(heads.sync_obs(x), dim=2)
    A = F.normalize(heads.sync_mus(sync_fast.transpose(1, 2)).transpose(1, 2), dim=2)  # [B, OBS + 2 m, E]
    cross = torch.einsum("ite,jte->ij", M, A[:, m : m + bd.OBS]) / bd.OBS
    shifted = torch.stack([(M * A[:, m + d : m + d + bd.OBS]).sum(2).mean(1) for d in SYNC_SHIFTS], 1)
    own = cross.diag()
    if exclude is not None:
        cross = cross.masked_fill(exclude, -1e9)
    logits = heads.scales()[2] * torch.cat([cross, shifted], 1)
    y = torch.arange(B)
    return F.cross_entropy(logits, y), (logits.argmax(1) == y).float().mean(), (own[:, None] > shifted).all(1).float().mean()


def info_nce(zm, zt, scale, exclude=None):
    """Symmetric InfoNCE over the batch; also motion->music top-1 accuracy.
    exclude[B, B]: pairs not to be used as negatives."""
    logits = scale * zm @ zt.T
    if exclude is not None:
        logits = logits.masked_fill(exclude, -1e9)
    y = torch.arange(len(zm))
    loss = 0.5 * (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y))
    return loss, (logits.argmax(1) == y).float().mean()


def load_split(pattern, test_names):
    """-> train tracks, test tracks, stats (fitted on train only)."""
    paths = sorted(glob.glob(pattern))
    raw = [bd.load_track(p) for p in paths]
    train, stats = bd.prepare([t for t in raw if t["name"] not in test_names])
    test, _ = bd.prepare([t for t in raw if t["name"] in test_names], stats)
    return train, test, stats


def save(path, body, heads, args, stats, step, dims):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        dict(body=body.state_dict() if body else None, heads=heads.state_dict(), args=vars(args), stats=stats, step=step, **dims),
        path,
    )


def load_ckpt(path):
    """-> body (None for a reference checkpoint), heads, checkpoint dict."""
    ck = torch.load(path, weights_only=False)
    a = ck["args"]
    body = None
    if not a["reference"]:
        body = Body(ck["n_fast"], ck["n_slow"], use_slow=not a["no_slow"])
        body.load_state_dict(ck["body"])
        body.eval()
    heads = Heads(ck["n_in"], a["observe"], ck["n_fast"])
    heads.load_state_dict(ck["heads"])
    return body, heads.eval(), ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", default="data/signals/*.npz")
    ap.add_argument("--test", default="blokone_the_storm", help="comma-separated held-out track names")
    ap.add_argument("--out", default="out/e3")
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--minutes", type=float, default=0, help="stop after this much wall time (0 = no limit)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--noise", type=float, default=0.25, help="observer noise sigma on q")
    ap.add_argument("--effort", type=float, default=0.03, help="weight of mean u^2")
    ap.add_argument("--effort-alpha", type=float, default=0.7, help="effort price = effort * exp(-alpha * level); 0 = flat")
    ap.add_argument("--w-sync", type=float, default=1.0, help="weight of the frame-aligned sync term; 0 = off")
    ap.add_argument("--w-now", type=float, default=1.0)
    ap.add_argument("--w-next", type=float, default=1.0)
    ap.add_argument("--no-slow", action="store_true", help="reactive body: no slow features")
    ap.add_argument("--shuffle-slow", action="store_true", help="slow features from another track/time")
    ap.add_argument("--no-demean", action="store_true", help="observer sees raw q, static pose included")
    ap.add_argument("--observe-velocity", action="store_true", help="observer sees 25 Hz differences of q only")
    ap.add_argument("--next-target", choices=["delta", "raw"], default="delta")
    ap.add_argument("--match-frac", type=float, default=0.5, help="fraction of the batch in present-matched groups")
    ap.add_argument("--match-group", type=int, default=4, help="windows per present-matched group")
    ap.add_argument("--reference", choices=["full", "fast"], default=None, help="no body: heads on the features")
    # the per-frame tensors are tiny: more intra-op threads only add overhead
    # (measured), so parallelism is better spent on concurrent runs
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=250)
    args = ap.parse_args()
    args.observe = "velocity" if args.observe_velocity else "raw" if args.no_demean else "demean"

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    train, test, stats = load_split(args.data, args.test.split(","))
    n_fast, n_slow = train[0]["fast"].shape[1], train[0]["slow"].shape[1]
    print(f"{len(train)} train / {len(test)} test tracks, fast {n_fast}, slow {n_slow}")

    body = None if args.reference else Body(n_fast, n_slow, use_slow=not args.no_slow)
    n_in = {None: N_COORD, "fast": n_fast, "full": n_fast + n_slow}[args.reference]
    dims = dict(n_fast=n_fast, n_slow=n_slow, n_in=n_in)
    heads = Heads(n_in, args.observe, n_fast)
    params = (list(body.parameters()) if body else []) + list(heads.parameters())
    if body:
        print(f"controller params {sum(p.numel() for p in body.parameters())}")
    opt = torch.optim.Adam(params, lr=args.lr)
    log_path = os.path.join(args.out, f"{args.name}.jsonl")
    ckpt_path = os.path.join(args.out, "ckpt", f"{args.name}.pt")
    os.makedirs(args.out, exist_ok=True)
    log = open(log_path, "w")
    t_start = t_last = time.time()
    step_last = 0

    for step in range(1, args.steps + 1):
        burn = 200 if args.reference else int(rng.integers(15, 26)) * 10  # 3-5 s, on the 0.2 s grid
        b = bd.sample_batch(
            train, args.batch, burn, rng, args.shuffle_slow, args.next_target == "delta", args.match_frac, args.match_group
        )
        if body:
            out = body.unroll(b["fast"], b["slow"])
            q_obs = out["q"][:, burn:]
            zm_now, zm_next = heads.observe(q_obs, args.noise)
            effort = (out["u"] ** 2).mean()
            priced = (torch.exp(-args.effort_alpha * b["level"])[..., None] * out["u"] ** 2).mean()
        else:
            zm_now, zm_next = heads.embed(reference_input(b, args.reference))
            effort = priced = torch.zeros(())
        s_now, s_next = heads.scales()[:2]
        near = bd.near_mask(b["track"], b["t0"])
        l_sync = a_sync = a_shift = torch.zeros(())
        if body and args.w_sync > 0:
            l_sync, a_sync, a_shift = sync_loss(heads, q_obs, out["v"][:, burn:], b["sync"], args.noise, near)
        l_now, a_now = info_nce(zm_now, heads.enc_now(b["now"]), s_now, near)
        l_next, a_next = info_nce(zm_next, heads.enc_next(b["next"]), s_next, near)
        loss = args.w_now * l_now + args.w_next * l_next + args.w_sync * l_sync + args.effort * priced
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        done = step == args.steps or (args.minutes and time.time() - t_start > 60 * args.minutes)
        if step % args.log_every == 0 or done:
            rec = dict(
                step=step,
                minutes=round((time.time() - t_start) / 60, 2),
                steps_per_s=round((step - step_last) / (time.time() - t_last), 2),
                loss=loss.item(),
                nce_now=l_now.item(),
                nce_next=l_next.item(),
                acc_now=a_now.item(),
                acc_next=a_next.item(),
                scale_now=s_now.item(),
                scale_next=s_next.item(),
            )
            if body:
                with torch.no_grad():
                    q_std = q_obs.std(dim=1).mean(0)  # per coordinate: std over time, mean over batch
                    lv = b["level"][:, burn:].mean(1)  # per-window level vs per-window motion energy
                    en = (out["v"][:, burn:] ** 2).sum(2).mean(1)
                    rec.update(
                        nce_sync=l_sync.item(),
                        acc_sync=a_sync.item(),
                        acc_shift=a_shift.item(),
                        level_energy_corr=torch.corrcoef(torch.stack([lv, en]))[0, 1].item(),
                        effort=effort.item(),
                        u_sat=(out["u"].abs() > 0.95).float().mean().item(),
                        q_std_min=q_std.min().item(),
                        q_std_mean=q_std.mean().item(),
                        q_abs_max=q_obs.abs().max().item(),
                        # across-window spread of the window-mean pose
                        pose_std=q_obs.mean(1).std(0).mean().item(),
                        stiff_std=out["stiff"][:, burn:].mean(1).std(0).mean().item(),
                    )
            if test and (step % args.eval_every == 0 or done):
                from .eval_body import retrieval

                r = retrieval(body, heads, test, vars(args), mode="burnin")
                rec.update({f"test_{k}": r["same"][k] for k in ("now_top1", "next_top1", "next_top5", "next_nce")})
                rec.update({f"test_matched_{k}": r["matched"][k] for k in ("next_top1", "next_top5", "next_nce")})
                heads.train()
                if body:
                    body.train()
                save(ckpt_path, body, heads, args, stats, step, dims)
            t_last, step_last = time.time(), step  # evaluation time is not counted
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
        if done:
            break
    save(ckpt_path, body, heads, args, stats, step, dims)
    print("saved", ckpt_path)


if __name__ == "__main__":
    main()
