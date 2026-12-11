"""python -m jammer.train_body --name full --test blokone_the_storm [--no-slow]

Trains the body controller (docs/e3-body.md). Each sequence is a burn-in
from rest (about 4 s, length randomised per batch) followed by a 4 s observed
window. An observer sees only the body coordinates q of the observed window
at 25 Hz plus Gaussian noise -- never u, the features or velocities -- and
must pick out, among the batch, the music of the same 4 s ("now") and of the
following 8 s ("next"). Half of each batch comes from one track at times at
least 12 s apart.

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
from .body import N_COORD, Body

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
    """The observer (motion -> two embeddings) and the two music encoders."""

    def __init__(self):
        super().__init__()
        self.obs = nn.Sequential(
            nn.Conv1d(N_COORD, 64, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(64, 64, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(64, 64, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(64 * 13, 128),
            nn.GELU(),
        )
        self.obs_now, self.obs_next = nn.Linear(128, EMB), nn.Linear(128, EMB)
        self.enc_now, self.enc_next = MusicEncoder(), MusicEncoder()
        self.log_scale = nn.Parameter(torch.full((2,), np.log(10.0)))

    def observe(self, q_obs, noise, generator=None):
        """q_obs[B, 200, 16] at 50 Hz -> 25 Hz, add noise, embed."""
        x = q_obs[:, ::2]
        if noise > 0:
            x = x + noise * torch.randn(x.shape, generator=generator)
        h = self.obs(x.transpose(1, 2))
        return F.normalize(self.obs_now(h), dim=1), F.normalize(self.obs_next(h), dim=1)

    def scales(self):
        return self.log_scale.clamp(max=np.log(50.0)).exp()


def info_nce(zm, zt, scale):
    """Symmetric InfoNCE over the batch; also motion->music top-1 accuracy."""
    logits = scale * zm @ zt.T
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


def save(path, body, heads, args, stats, step):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        dict(
            body=body.state_dict(),
            heads=heads.state_dict(),
            args=vars(args),
            stats=stats,
            step=step,
            n_fast=body.n_fast,
            n_slow=body.n_slow,
        ),
        path,
    )


def load_ckpt(path):
    ck = torch.load(path, weights_only=False)
    body = Body(ck["n_fast"], ck["n_slow"], use_slow=not ck["args"]["no_slow"])
    heads = Heads()
    body.load_state_dict(ck["body"])
    heads.load_state_dict(ck["heads"])
    return body.eval(), heads.eval(), ck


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
    ap.add_argument("--w-now", type=float, default=1.0)
    ap.add_argument("--w-next", type=float, default=1.0)
    ap.add_argument("--no-slow", action="store_true", help="reactive body: no slow features")
    ap.add_argument("--shuffle-slow", action="store_true", help="slow features from another track/time")
    # the per-frame tensors are tiny: more intra-op threads only add overhead
    # (measured), so parallelism is better spent on concurrent runs
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=250)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    train, test, stats = load_split(args.data, args.test.split(","))
    n_fast, n_slow = train[0]["fast"].shape[1], train[0]["slow"].shape[1]
    print(f"{len(train)} train / {len(test)} test tracks, fast {n_fast}, slow {n_slow}")

    body = Body(n_fast, n_slow, use_slow=not args.no_slow)
    heads = Heads()
    params = list(body.parameters()) + list(heads.parameters())
    print(f"controller params {sum(p.numel() for p in body.parameters())}")
    opt = torch.optim.Adam(params, lr=args.lr)
    log_path = os.path.join(args.out, f"{args.name}.jsonl")
    ckpt_path = os.path.join(args.out, "ckpt", f"{args.name}.pt")
    os.makedirs(args.out, exist_ok=True)
    log = open(log_path, "w")
    t_start = t_last = time.time()
    step_last = 0

    for step in range(1, args.steps + 1):
        burn = int(rng.integers(15, 26)) * 10  # 3-5 s, on the 0.2 s grid
        b = bd.sample_batch(train, args.batch, burn, rng, shuffle_slow=args.shuffle_slow)
        out = body.unroll(b["fast"], b["slow"])
        q_obs = out["q"][:, burn:]
        zm_now, zm_next = heads.observe(q_obs, args.noise)
        s_now, s_next = heads.scales()
        l_now, a_now = info_nce(zm_now, heads.enc_now(b["now"]), s_now)
        l_next, a_next = info_nce(zm_next, heads.enc_next(b["next"]), s_next)
        effort = (out["u"] ** 2).mean()
        loss = args.w_now * l_now + args.w_next * l_next + args.effort * effort
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        done = step == args.steps or (args.minutes and time.time() - t_start > 60 * args.minutes)
        if step % args.log_every == 0 or done:
            with torch.no_grad():
                q_std = q_obs.std(dim=1).mean(0)  # per coordinate: std over time, mean over batch
                rec = dict(
                    step=step,
                    minutes=round((time.time() - t_start) / 60, 2),
                    steps_per_s=round((step - step_last) / (time.time() - t_last), 2),
                    loss=loss.item(),
                    nce_now=l_now.item(),
                    nce_next=l_next.item(),
                    acc_now=a_now.item(),
                    acc_next=a_next.item(),
                    effort=effort.item(),
                    u_sat=(out["u"].abs() > 0.95).float().mean().item(),
                    q_std_min=q_std.min().item(),
                    q_std_mean=q_std.mean().item(),
                    q_abs_max=q_obs.abs().max().item(),
                    # across-window spread of the window-mean pose (is the pose informative?)
                    pose_std=q_obs.mean(1).std(0).mean().item(),
                    stiff_std=out["stiff"][:, burn:].mean(1).std(0).mean().item(),
                    scale_now=s_now.item(),
                    scale_next=s_next.item(),
                )
            if test and (step % args.eval_every == 0 or done):
                from .eval_body import retrieval

                r = retrieval(body, heads, test, noise=args.noise, mode="burnin")
                rec.update({f"test_{k}": v for k, v in r["same"].items()})
                body.train(), heads.train()
                save(ckpt_path, body, heads, args, stats, step)
            t_last, step_last = time.time(), step  # evaluation time is not counted
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
        if done:
            break
    save(ckpt_path, body, heads, args, stats, step)
    print("saved", ckpt_path)


if __name__ == "__main__":
    main()
