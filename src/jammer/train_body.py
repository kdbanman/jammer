"""python -m jammer.train_body --name full --test blokone_the_storm [--no-slow]

Trains the body controller (docs/e3-body.md). Each sequence is a burn-in
(about 4 s, length randomised per batch) followed by a 4 s observed window.
The burn-in starts from rest in a quarter of the batches; in the others it
starts from the state reached by a warm-up rollout without gradient over
the preceding 0-60 s of the track (--warm-max, --rest-frac), so that the
body is trained in the states a whole-track rollout visits. An observer sees only the body coordinates q of the observed window
at 25 Hz plus Gaussian noise -- never u, the features or velocities -- and
must pick out, among the batch, the music of the same 4 s ("now") and of the
following 8 s ("next"). By default the observer is blind to static pose
(the window mean of each coordinate is removed), the "next" target is the
change relative to the observed 4 s, and half of each batch is groups of
present-matched windows: same track, >= 12 s apart, nearly the same "now"
descriptor statistics -- negatives a purely reactive body cannot separate.

Two further terms, on by default: the effort price per frame is
effort * exp(-effort_alpha * level(t)) (moving is cheap when the music is
loud, dear when it is quiet), and an accent term (see accent_corr) that pays
for sudden speed-ups landing on the onsets of the sound.

--data is either a glob of E0 signal files (default) or the corpus export
directory; with the export, training uses its train split and the periodic
check a fixed subset of its val split. --slow picks what the slow pathway is
given: long (the full body), short (forecasts of the acoustic short-context
model) or none (the reactive body).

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
from .body import N_COORD, SLOW_EVERY, Body, lag_fast

EMB = 64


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

    def __init__(self, n_in=N_COORD, observe="demean"):
        super().__init__()
        self.observe_mode = observe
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
        self.log_scale = nn.Parameter(torch.full((2,), np.log(10.0)))  # now, next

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
        return self.log_scale.clamp(max=np.log(50.0)).exp()  # now, next


def reference_input(b, kind, fast_lags):
    """Observer input for the no-body references, at 25 Hz, with the
    controller's availability lags. "fast": lagged fast features of the
    observed window. "full": lagged fast and slow (held) features over
    burn-in + window, i.e. everything the controller is given."""
    fast, slow, burn = b["fast"], b["slow"], b["burn"]
    B = len(fast)
    x = lag_fast(fast, fast_lags)
    if kind == "fast":
        x = x[:, burn:]
    else:
        held = torch.cat([torch.zeros_like(slow[:, :1]), slow[:, :-1]], 1).repeat_interleave(SLOW_EVERY, 1)
        x = torch.cat([x, held], 2)
    return x.reshape(B, x.shape[1] // 2, 2, -1).mean(2)


def accent(x):
    """[B, L] -> sudden rises: x minus its centred 0.5 s mean, rectified."""
    m = F.avg_pool1d(x[:, None], 25, stride=1, padding=12, count_include_pad=False)[:, 0]
    return F.relu(x - m)


def accent_corr(v_obs, onset_in):
    """Mean over windows of the correlation, within the window, between the
    movement accent (accent of limb speed, 50 Hz) and the onset accent
    (accent of the flux column exactly as the controller received it, i.e.
    delayed by its availability lag and no more). v_obs[B, L, 16],
    onset_in[B, L]. Any further delay between sound and movement lowers it."""
    speed = torch.sqrt((v_obs[:, :, :13] ** 2).sum(2) + 1e-4)
    a, o = accent(speed), accent(onset_in)
    a, o = a - a.mean(1, keepdim=True), o - o.mean(1, keepdim=True)
    return ((a * o).sum(1) / (a.norm(dim=1) * o.norm(dim=1) + 1e-6)).mean()


def info_nce(zm, zt, scale, exclude=None):
    """Symmetric InfoNCE over the batch; also motion->music top-1 accuracy.
    exclude[B, B]: pairs not to be used as negatives."""
    logits = scale * zm @ zt.T
    if exclude is not None:
        logits = logits.masked_fill(exclude, -1e9)
    y = torch.arange(len(zm))
    loss = 0.5 * (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y))
    return loss, (logits.argmax(1) == y).float().mean()


VAL_TRACKS = 16  # export: tracks of the val split used for the periodic check


def load_split(data, test_names, slow="long"):
    """-> train tracks, check tracks, stats (fitted on train only). data: a
    glob of E0 files (check tracks = test_names) or the export directory
    (train split; check tracks = a fixed subset of the val split)."""
    if os.path.isdir(data):
        train, stats = bd.prepare(bd.load_export_corpus(data, slow, "train"))
        test, _ = bd.prepare(bd.load_export_corpus(data, slow, "val", limit=VAL_TRACKS), stats)
        return train, test, stats
    raw = [bd.load_track(p) for p in sorted(glob.glob(data))]
    train, stats = bd.prepare([t for t in raw if t["name"] not in test_names])
    test, _ = bd.prepare([t for t in raw if t["name"] in test_names], stats)
    return train, test, stats


def save(path, body, heads, args, stats, step, dims, opt=None, minutes=0.0):
    """opt and minutes (wall time used so far) are what --resume needs. The
    file is written under a temporary name and renamed, so a kill during a
    save never leaves a truncated checkpoint."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        dict(body=body.state_dict() if body else None, heads=heads.state_dict(), args=vars(args), stats=stats, step=step,
             opt=opt.state_dict() if opt else None, minutes=minutes, **dims),
        path + ".tmp",
    )
    os.replace(path + ".tmp", path)


def load_ckpt(path):
    """-> body (None for a reference checkpoint), heads, checkpoint dict."""
    ck = torch.load(path, weights_only=False)
    a = ck["args"]
    body = None
    if not a["reference"]:
        body = Body(ck["n_fast"], ck["n_slow"], use_slow=a["slow"] != "none", fast_lags=ck["fast_lags"])
        body.load_state_dict(ck["body"])
        body.eval()
    heads = Heads(ck["n_in"], a["observe"])
    heads.load_state_dict(ck["heads"])
    return body, heads.eval(), ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", default="data/signals/*.npz", help="glob of E0 files, or the export directory")
    ap.add_argument("--test", default="blokone_the_storm", help="comma-separated held-out track names")
    ap.add_argument("--out", default="out/e3")
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--minutes", type=float, default=0, help="stop after this much wall time (0 = no limit)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--noise", type=float, default=0.25, help="observer noise sigma on q")
    ap.add_argument("--effort", type=float, default=0.08, help="weight of mean u^2")
    ap.add_argument("--warm-max", type=float, default=60.0, help="longest no-gradient warm-up rollout, s; 0 = always from rest")
    ap.add_argument("--rest-frac", type=float, default=0.25, help="fraction of batches that start from rest")
    ap.add_argument("--ckpt-minutes", type=float, default=15.0, help="also checkpoint this often (and keep a _latest copy)")
    ap.add_argument("--resume", action="store_true",
                    help="continue from <name>_latest.pt if it exists: model, optimiser, step and wall time used")
    ap.add_argument("--effort-alpha", type=float, default=0.7, help="effort price = effort * exp(-alpha * level); 0 = flat")
    ap.add_argument("--w-accent", type=float, default=1.0, help="weight of the accent correlation term; 0 = off")
    ap.add_argument("--w-now", type=float, default=1.0)
    ap.add_argument("--w-next", type=float, default=1.0)
    ap.add_argument("--slow", choices=["long", "short", "none"], default="long", help="slow inputs; none = reactive body")
    ap.add_argument("--no-slow", action="store_true", help="same as --slow none")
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
    args.slow = "none" if args.no_slow else args.slow

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    train, test, stats = load_split(args.data, args.test.split(","), args.slow)
    lags = train[0]["fast_lags"]
    n_fast, n_slow = train[0]["fast"].shape[1], train[0]["slow"].shape[1]
    print(f"{len(train)} train / {len(test)} test tracks, fast {n_fast}, slow {n_slow}")

    body = None if args.reference else Body(n_fast, n_slow, use_slow=args.slow != "none", fast_lags=lags)
    n_in = {None: N_COORD, "fast": n_fast, "full": n_fast + n_slow}[args.reference]
    dims = dict(n_fast=n_fast, n_slow=n_slow, n_in=n_in, fast_lags=lags)
    heads = Heads(n_in, args.observe)
    params = (list(body.parameters()) if body else []) + list(heads.parameters())
    if body:
        print(f"controller params {sum(p.numel() for p in body.parameters())}")
    opt = torch.optim.Adam(params, lr=args.lr)
    log_path = os.path.join(args.out, f"{args.name}.jsonl")
    ckpt_path = os.path.join(args.out, "ckpt", f"{args.name}.pt")
    os.makedirs(args.out, exist_ok=True)
    latest = ckpt_path[:-3] + "_latest.pt"
    step0, used = 0, 0.0
    if args.resume and os.path.exists(latest):
        ck = torch.load(latest, weights_only=False)
        if body:
            body.load_state_dict(ck["body"])
        heads.load_state_dict(ck["heads"])
        opt.load_state_dict(ck["opt"])
        step0, used = ck["step"], ck["minutes"]
        rng = np.random.default_rng([args.seed, step0])  # the sampler is not saved; continue with a fresh stream
        torch.manual_seed(args.seed + step0)
        print(f"resumed from {latest}: step {step0}, {used:.1f} min used", flush=True)
    log = open(log_path, "a" if step0 else "w")
    t_last = t_ckpt = time.time()
    t_start = t_last - 60 * used
    step_last = step0
    step = step0
    elapsed = lambda: (time.time() - t_start) / 60

    for step in range(step0 + 1, args.steps + 1):
        burn = 200 if args.reference else int(rng.integers(15, 26)) * 10  # 3-5 s, on the 0.2 s grid
        warm = 0
        if body and args.warm_max > 0 and rng.random() >= args.rest_frac:
            warm = int(rng.integers(0, int(args.warm_max * 5) + 1)) * 10
        b = bd.sample_batch(
            train, args.batch, burn, rng, args.shuffle_slow, args.next_target == "delta", args.match_frac, args.match_group, warm
        )
        if body:
            out = body.unroll(b["fast"], b["slow"], warm=warm, start=b["start"])
            q_obs = out["q"][:, burn:]
            zm_now, zm_next = heads.observe(q_obs, args.noise)
            effort = (out["u"] ** 2).mean()
            priced = (torch.exp(-args.effort_alpha * b["level"])[..., None] * out["u"] ** 2).mean()
        else:
            zm_now, zm_next = heads.embed(reference_input(b, args.reference, lags))
            effort = priced = torch.zeros(())
        s_now, s_next = heads.scales()[:2]
        near = bd.near_mask(b["track"], b["t0"])
        acc_corr = torch.zeros(())
        if body and args.w_accent > 0:
            acc_corr = accent_corr(out["v"][:, burn:], out["fast_in"][:, burn:, bd.FLUX_COL])
        l_now, a_now = info_nce(zm_now, heads.enc_now(b["now"]), s_now, near)
        l_next, a_next = info_nce(zm_next, heads.enc_next(b["next"]), s_next, near)
        loss = args.w_now * l_now + args.w_next * l_next + args.effort * priced - args.w_accent * acc_corr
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
                        accent_corr=acc_corr.item(),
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

                r = retrieval(body, heads, test, vars(args), mode="burnin", lags=lags)
                rec.update({f"test_{k}": r["same"][k] for k in ("now_top1", "next_top1", "next_top5", "next_nce")})
                rec.update({f"test_matched_{k}": r["matched"][k] for k in ("next_top1", "next_top5", "next_nce")})
                heads.train()
                if body:
                    body.train()
                save(ckpt_path, body, heads, args, stats, step, dims, opt, elapsed())
            t_last, step_last = time.time(), step  # evaluation time is not counted
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
        if time.time() - t_ckpt > 60 * args.ckpt_minutes:
            t_ckpt = time.time()
            save(ckpt_path, body, heads, args, stats, step, dims, opt, elapsed())
            save(latest, body, heads, args, stats, step, dims, opt, elapsed())
        if done:
            break
    save(ckpt_path, body, heads, args, stats, step, dims, opt, elapsed())
    save(latest, body, heads, args, stats, step, dims, opt, elapsed())
    print("saved", ckpt_path)


if __name__ == "__main__":
    main()
