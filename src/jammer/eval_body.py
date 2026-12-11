"""Evaluation of trained bodies (docs/e3-body.md).

    python -m jammer.eval_body retrieval out/e3/ckpt/full.pt [--tracks a,b]
    python -m jammer.eval_body drops full=out/e3/ckpt/full.pt reactive=out/e3/ckpt/reactive.pt -o out/e3/drops.png
    python -m jammer.eval_body rollout out/e3/ckpt/full.pt --tracks a,b

retrieval: on held-out tracks, windows every 2 s; for each motion window,
rank the music of all windows ("now": same 4 s, "next": following 8 s).
Candidates from the same track closer than 12 s (overlapping audio) are
excluded. Reported with (a) all remaining candidates and (b) same-track
candidates only. Two ways of producing the motion: "rollout" (the whole
track from rest, as rendered) and "burnin" (4 s from rest before each
window, as trained).

drops: drop-aligned (-20 .. +10 s) body speed, stiffness and distance of the
pose from its causal 16 s running mean, mean +- sem over drops, one line per
checkpoint. Drop times are non-causal labels used for analysis only.

rollout: trajectory files for the renderer, produced with streaming
inference.

    python -m jammer.eval_body plot out/e3/traj/a.npz --at 54.6 -o out/e3/a_q.png

plot: the 16 coordinates of a trajectory file around a time (a quick check
that the motion is neither flat, saturated nor jitter).
"""

import argparse
import glob
import json
import os

import numpy as np
import torch

from . import bodydata as bd
from .body import FPS, rollout_stream

PRE, POST = 20.0, 10.0
COLORS = ["#2a6fbb", "#c2410c", "#2f9e6e", "#8e4fbf"]


def trailing_mean(x, seconds, fr=FPS):
    """Causal moving average along axis 0 (value at t averages up to t)."""
    n = max(int(round(seconds * fr)), 1)
    c = np.cumsum(np.concatenate([np.zeros((1,) + x.shape[1:]), x.astype(np.float64)]), axis=0)
    i = np.arange(len(x)) + 1
    j = np.maximum(i - n, 0)
    return (c[i] - c[j]) / (i - j).reshape((-1,) + (1,) * (x.ndim - 1))


def shifted_slow(track):
    """The shuffled-slow control at test time: slow features of the same
    track half a track away."""
    return {**track, "slow": np.roll(track["slow"], len(track["slow"]) // 2, axis=0)}


@torch.no_grad()
def unroll_track(body, track):
    """Whole track from rest -> dict of numpy [T, .] arrays."""
    out = body.unroll(torch.from_numpy(track["fast"])[None], torch.from_numpy(track["slow"])[None])
    return {k: v[0].numpy() for k, v in out.items()}


def _rank_metrics(zm, zt, scale, track, t0, same_only):
    sim = scale * zm @ zt.T
    same = track[:, None] == track[None, :]
    eye = torch.eye(len(zm), dtype=torch.bool)
    near = same & ((t0[:, None] - t0[None, :]).abs() < bd.MIN_GAP) & ~eye
    cand = ~near & (same if same_only else True)
    sim = sim.masked_fill(~cand, -float("inf"))
    true = sim.diag()
    rank = (sim > true[:, None]).sum(1)
    n = cand.sum(1).float()
    return dict(
        top1=(rank == 0).float().mean().item(),
        top5=(rank < 5).float().mean().item(),
        nce=(torch.logsumexp(sim, 1) - true).mean().item(),
        chance_top1=(1 / n).mean().item(),
        chance_top5=(5 / n).clamp(max=1).mean().item(),
        chance_nce=n.log().mean().item(),
        n_cand=n.mean().item(),
    )


@torch.no_grad()
def retrieval(body, heads, tracks, noise=0.1, mode="rollout", hop_s=2.0, shuffle_slow=False, seed=0):
    """-> {"all": {now_top1, ..., next_top1, ...}, "same": {...}, "n": windows}."""
    body.eval(), heads.eval()
    g = torch.Generator().manual_seed(seed)
    if shuffle_slow:
        tracks = [shifted_slow(t) for t in tracks]
    zs = {k: [] for k in ("m_now", "m_next", "t_now", "t_next")}
    tid, t0s = [], []
    for i, tr in enumerate(tracks):
        starts = bd.BURN_MAX + bd.SLOW_EVERY * np.arange(0, bd.n_starts(tr), int(hop_s * FPS) // bd.SLOW_EVERY)
        if len(starts) == 0:
            continue
        if mode == "rollout":
            q = torch.from_numpy(unroll_track(body, tr)["q"])
            q_obs = torch.stack([q[s : s + bd.OBS] for s in starts])
        else:
            q_obs = []
            for a in range(0, len(starts), 128):
                b = bd.collate([tr], [(0, int(s)) for s in starts[a : a + 128]], 4 * FPS)
                q_obs.append(body.unroll(b["fast"], b["slow"])["q"][:, 4 * FPS :])
            q_obs = torch.cat(q_obs)
        m_now, m_next = heads.observe(q_obs, noise, generator=g)
        zs["m_now"].append(m_now)
        zs["m_next"].append(m_next)
        zs["t_now"].append(heads.enc_now(torch.from_numpy(np.stack([bd.music_now(tr, s) for s in starts]))))
        zs["t_next"].append(heads.enc_next(torch.from_numpy(np.stack([bd.music_next(tr, s) for s in starts]))))
        tid += [i] * len(starts)
        t0s += list(starts)
    zs = {k: torch.cat(v) for k, v in zs.items()}
    tid, t0s = torch.tensor(tid), torch.tensor(np.array(t0s))
    s_now, s_next = heads.scales()
    res = {"n": len(tid)}
    for key, same_only in (("all", False), ("same", True)):
        r_now = _rank_metrics(zs["m_now"], zs["t_now"], s_now, tid, t0s, same_only)
        r_next = _rank_metrics(zs["m_next"], zs["t_next"], s_next, tid, t0s, same_only)
        res[key] = {**{f"now_{k}": v for k, v in r_now.items()}, **{f"next_{k}": v for k, v in r_next.items()}}
    return res


def load_for(ck, pattern, names=None):
    """Tracks prepared with a checkpoint's statistics. names=None -> the
    checkpoint's held-out tracks."""
    names = names or ck["args"]["test"].split(",")
    raw = [bd.load_track(p) for p in sorted(glob.glob(pattern)) if os.path.splitext(os.path.basename(p))[0] in names]
    return bd.prepare(raw, ck["stats"])[0]


def motion_stats(body, track):
    """Per-frame speed |q'|, mean stiffness in [0,1], pose distance from the
    causal 16 s running-mean pose; each smoothed with a 0.5 s trailing mean."""
    o = unroll_track(body, track)
    return {
        "speed |q'|": trailing_mean(np.linalg.norm(o["v"], axis=1), 0.5),
        "stiffness (0-1)": trailing_mean(o["stiff"].mean(1), 0.5),
        "pose distance from 16 s running mean": trailing_mean(np.linalg.norm(o["q"] - trailing_mean(o["q"], 16.0), axis=1), 0.5),
    }


def drop_curves(body, tracks):
    """-> {quantity: [n_drops, frames]} aligned to -PRE .. +POST around drops."""
    a, b = int(PRE * FPS), int(POST * FPS)
    segs = {}
    for tr in tracks:
        st = motion_stats(body, tr)
        for d in tr["drops"]:
            i = int(round(d * FPS))
            if i - a < 0 or i + b > len(tr["fast"]):
                continue
            for k, v in st.items():
                segs.setdefault(k, []).append(v[i - a : i + b])
    return {k: np.stack(v) for k, v in segs.items()}


def cmd_retrieval(args):
    from .train_body import load_ckpt

    body, heads, ck = load_ckpt(args.ckpt)
    tracks = load_for(ck, args.data, args.tracks and args.tracks.split(","))
    res = {"ckpt": args.ckpt, "step": ck["step"], "tracks": [t["name"] for t in tracks]}
    for mode in ("rollout", "burnin"):
        res[mode] = retrieval(body, heads, tracks, noise=ck["args"]["noise"], mode=mode)
    if not ck["args"]["no_slow"]:
        res["rollout_shifted_slow"] = retrieval(body, heads, tracks, noise=ck["args"]["noise"], shuffle_slow=True)
    for mode, r in res.items():
        if not isinstance(r, dict):
            continue
        print(f"\n{mode}: {r['n']} windows")
        print("| negatives | target | top-1 | top-5 | InfoNCE | chance top-1 / top-5 / NCE |")
        print("|---|---|---|---|---|---|")
        for key in ("all", "same"):
            for tgt in ("now", "next"):
                m = lambda k: r[key][f"{tgt}_{k}"]
                print(
                    f"| {key} | {tgt} | {m('top1'):.3f} | {m('top5'):.3f} | {m('nce'):.2f} | "
                    f"{m('chance_top1'):.3f} / {m('chance_top5'):.3f} / {m('chance_nce'):.2f} |"
                )
    out = args.out or os.path.splitext(args.ckpt)[0].replace("/ckpt/", "/") + ".retrieval.json"
    json.dump(res, open(out, "w"), indent=1)
    print("wrote", out)


def cmd_drops(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .train_body import load_ckpt

    curves = {}
    for spec in args.ckpts:
        label, path = spec.split("=", 1)
        body, _, ck = load_ckpt(path)
        curves[label] = drop_curves(body, load_for(ck, args.data, args.tracks and args.tracks.split(",")))
    t = np.arange(-int(PRE * FPS), int(POST * FPS)) / FPS
    keys = list(next(iter(curves.values())))
    fig, axes = plt.subplots(len(keys), 1, figsize=(9, 2.6 * len(keys)), sharex=True)
    summary = {}
    for ax, k in zip(axes, keys):
        for (label, c), col in zip(curves.items(), COLORS):
            x = c[k]
            m, sem = x.mean(0), x.std(0) / np.sqrt(len(x))
            ax.plot(t, m, color=col, lw=1.5, label=f"{label} (n={len(x)} drops)")
            ax.fill_between(t, m - sem, m + sem, color=col, alpha=0.2, lw=0)
            summary.setdefault(label, {})[k] = {
                f"{a}..{b}s": float(x[:, (t >= a) & (t < b)].mean()) for a, b in ((-20, -8), (-8, -4), (-4, -1), (-1, 0), (0, 2), (2, 10))
            }
        ax.axvline(0, color="k", lw=0.8, ls=":")
        ax.set_ylabel(k, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    axes[-1].set_xlabel("time relative to drop (s)")
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=130)
    json.dump(summary, open(os.path.splitext(args.out)[0] + ".json", "w"), indent=1)
    print(json.dumps(summary, indent=1))
    print("wrote", args.out)


def cmd_rollout(args):
    from .train_body import load_ckpt

    body, _, ck = load_ckpt(args.ckpt)
    os.makedirs(args.out, exist_ok=True)
    for tr in load_for(ck, args.data, args.tracks and args.tracks.split(",")):
        q, tension, effort = rollout_stream(body, tr["fast"], tr["slow"])
        path = os.path.join(args.out, tr["name"] + ".npz")
        np.savez(path, q=q, fps=FPS, name=tr["name"], aux_tension=tension, aux_effort=effort)
        print(f"wrote {path}  q{q.shape} |q| max {np.abs(q).max():.2f} std {q.std(0).mean():.2f}")


def cmd_plot(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = np.load(args.ckpt)
    q, fps = d["q"], float(d["fps"])
    a, b = int(max(args.at - 20, 0) * fps), int(min(args.at + 10, len(q) / fps) * fps)
    t = np.arange(a, b) / fps
    fig, axes = plt.subplots(2, 1, figsize=(11, 9), sharex=True, height_ratios=[5, 1])
    for i in range(q.shape[1]):
        axes[0].axhline(-2 * i, color="0.85", lw=0.5)
        axes[0].plot(t, q[a:b, i] - 2 * i, lw=0.7, color=COLORS[i % 4])
    axes[0].set_yticks([-2 * i for i in range(q.shape[1])], [f"q{i}" for i in range(q.shape[1])])
    axes[0].set_title(f"{d['name']}: coordinates (grid spacing = 2 units) around t = {args.at:.1f} s", fontsize=9)
    for k, col in zip(("aux_tension", "aux_effort"), COLORS):
        axes[1].plot(t, d[k][a:b], lw=0.8, color=col, label=k[4:])
    axes[1].legend(frameon=False, fontsize=8, ncol=2)
    axes[1].set_xlabel("time (s)")
    for ax in axes:
        ax.axvline(args.at, color="k", lw=0.8, ls=":")
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    print("wrote", args.out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plot")
    p.add_argument("ckpt", metavar="traj", help="trajectory npz")
    p.add_argument("--at", type=float, required=True, help="time in s (e.g. a drop)")
    p.add_argument("-o", "--out", default="out/e3/q.png")
    for name in ("retrieval", "drops", "rollout"):
        p = sub.add_parser(name)
        p.add_argument("--data", default="data/signals/*.npz")
        p.add_argument("--tracks", default=None, help="comma-separated names (default: the checkpoint's held-out tracks)")
        if name == "drops":
            p.add_argument("ckpts", nargs="+", help="label=checkpoint")
            p.add_argument("-o", "--out", default="out/e3/drops.png")
        else:
            p.add_argument("ckpt")
            p.add_argument("-o", "--out", default="out/e3/traj" if name == "rollout" else None)
    args = ap.parse_args()
    {"retrieval": cmd_retrieval, "drops": cmd_drops, "rollout": cmd_rollout, "plot": cmd_plot}[args.cmd](args)


if __name__ == "__main__":
    main()
