"""Evaluation of trained bodies (docs/e3-body.md).

    python -m jammer.eval_body retrieval out/e3/ckpt/full.pt [--tracks a,b]
    python -m jammer.eval_body drops full=out/e3/ckpt/full.pt reactive=out/e3/ckpt/reactive.pt -o out/e3/drops.png
    python -m jammer.eval_body rollout out/e3/ckpt/full.pt --tracks a,b

retrieval: on held-out tracks, windows every 2 s; for each motion window,
rank the music of all windows ("now": same 4 s, "next": following 8 s).
Candidates from the same track closer than 12 s (overlapping audio) are
excluded. Reported with (a) all remaining candidates, (b) same-track
candidates only and (c) "matched": only the 16 windows whose "now"
descriptor statistics are nearest to the anchor's (same track first) -- a
purely reactive body cannot tell these apart, so "next" accuracy among them
is anticipation. Reference checkpoints (train_body --reference) are scored
the same way and bound what a body could carry. Two ways of producing the motion: "rollout" (the whole
track from rest, as rendered) and "burnin" (4 s from rest before each
window, as trained).

drops: drop-aligned (-20 .. +10 s) body speed, stiffness and distance of the
pose from its causal 16 s running mean, mean +- sem over drops, one line per
checkpoint. Drop times are non-causal labels used for analysis only.

rollout: trajectory files for the renderer, produced with streaming
inference.

    python -m jammer.eval_body plot out/e3/traj/a.npz --at 54.6 -o out/e3/a_q.png
    python -m jammer.eval_body spectrum out/e3/traj/*.npz

plot: the 16 coordinates of a trajectory file around a time (a quick check
that the motion is neither flat, saturated nor jitter). spectrum: share of
motion power per frequency band and the mean within-window (4 s) std.
"""

import argparse
import glob
import json
import os

import numpy as np
import torch

from . import bodydata as bd
from .body import FPS, rollout_stream
from .train_body import load_ckpt, reference_input

PRE, POST = 20.0, 10.0
MATCH_K = 16
BANDS = ((0, 0.2), (0.2, 1), (1, 4), (4, 25.01))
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


def _rank_metrics(zm, zt, scale, cand):
    """cand[N, N] bool: candidate set of each anchor (diagonal included)."""
    sim = (scale * zm @ zt.T).masked_fill(~cand, -float("inf"))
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


def candidate_sets(track, t0, summ, k=MATCH_K):
    """-> {"all", "same", "matched"}: [N, N] bool candidate masks."""
    eye = torch.eye(len(track), dtype=torch.bool)
    same = track[:, None] == track[None, :]
    ok = ~bd.near_mask(track, t0)
    d = torch.cdist(summ, summ) + 1e6 * (~same).float()  # same track first
    d = d.masked_fill(~ok | eye, float("inf"))
    kk = min(k, len(track) - 1)
    val, idx = d.topk(kk, dim=1, largest=False)
    matched = torch.zeros_like(eye).scatter(1, idx, torch.isfinite(val)) | eye
    return {"all": ok, "same": ok & same, "matched": matched}


@torch.no_grad()
def retrieval(body, heads, tracks, cfg, mode="rollout", hop_s=2.0, shuffle_slow=False, seed=0):
    """cfg: the checkpoint's training arguments (dict). body=None scores a
    reference checkpoint. -> {"all" | "same" | "matched": {now_top1, ...,
    next_top1, ...}, "n": windows}."""
    heads.eval()
    g = torch.Generator().manual_seed(seed)
    delta = cfg["next_target"] == "delta"
    if shuffle_slow:
        tracks = [shifted_slow(t) for t in tracks]
    zs = {k: [] for k in ("m_now", "m_next", "t_now", "t_next")}
    tid, t0s, summ = [], [], []
    for i, tr in enumerate(tracks):
        gi = np.arange(0, bd.n_grid(tr), max(int(round(hop_s * FPS / bd.GRID)), 1))
        starts = bd.grid_frame(gi)
        if len(starts) == 0:
            continue
        if body is not None and mode == "rollout":
            q = torch.from_numpy(unroll_track(body, tr)["q"])
            m_now, m_next = heads.observe(torch.stack([q[s : s + bd.OBS] for s in starts]), cfg["noise"], generator=g)
        else:
            m_now, m_next = [], []
            for a in range(0, len(starts), 128):
                b = bd.collate([tr], [(0, int(s)) for s in starts[a : a + 128]], 4 * FPS)
                if body is None:
                    zn, zx = heads.embed(reference_input(b, cfg["reference"]))
                else:
                    zn, zx = heads.observe(body.unroll(b["fast"], b["slow"])["q"][:, 4 * FPS :], cfg["noise"], generator=g)
                m_now.append(zn)
                m_next.append(zx)
            m_now, m_next = torch.cat(m_now), torch.cat(m_next)
        zs["m_now"].append(m_now)
        zs["m_next"].append(m_next)
        zs["t_now"].append(heads.enc_now(torch.from_numpy(np.stack([bd.music_now(tr, s) for s in starts]))))
        zs["t_next"].append(heads.enc_next(torch.from_numpy(np.stack([bd.music_next(tr, s, delta) for s in starts]))))
        tid += [i] * len(starts)
        t0s += list(starts)
        summ.append(torch.from_numpy(tr["summ"][gi]))
    zs = {k: torch.cat(v) for k, v in zs.items()}
    tid, t0s = torch.tensor(tid), torch.tensor(np.array(t0s))
    s_now, s_next = heads.scales()
    res = {"n": len(tid)}
    for key, cand in candidate_sets(tid, t0s, torch.cat(summ)).items():
        r_now = _rank_metrics(zs["m_now"], zs["t_now"], s_now, cand)
        r_next = _rank_metrics(zs["m_next"], zs["t_next"], s_next, cand)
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
    body, heads, ck = load_ckpt(args.ckpt)
    tracks = load_for(ck, args.data, args.tracks and args.tracks.split(","))
    res = {"ckpt": args.ckpt, "step": ck["step"], "tracks": [t["name"] for t in tracks]}
    cfg = ck["args"]
    if body is None:
        res["reference_" + cfg["reference"]] = retrieval(None, heads, tracks, cfg)
    else:
        for mode in ("rollout", "burnin"):
            res[mode] = retrieval(body, heads, tracks, cfg, mode=mode)
        if not cfg["no_slow"]:
            res["rollout_shifted_slow"] = retrieval(body, heads, tracks, cfg, shuffle_slow=True)
    for mode, r in res.items():
        if not isinstance(r, dict):
            continue
        print(f"\n{mode}: {r['n']} windows")
        print("| negatives | target | top-1 | top-5 | InfoNCE | chance top-1 / top-5 / NCE |")
        print("|---|---|---|---|---|---|")
        for key in ("all", "same", "matched"):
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


def spectrum(q, fps=FPS):
    """-> share of motion power (mean removed, all coordinates pooled) per
    band of BANDS, and the mean std within non-overlapping 4 s windows."""
    P = np.abs(np.fft.rfft(q - q.mean(0), axis=0)) ** 2
    f = np.fft.rfftfreq(len(q), 1 / fps)
    share = [float(P[(f >= a) & (f < b)].sum() / P.sum()) for a, b in BANDS]
    n = int(4 * fps)
    w = q[: len(q) // n * n].reshape(-1, n, q.shape[1])
    return share, float(w.std(1).mean())


def cmd_spectrum(args):
    print("| trajectory | <0.2 Hz | 0.2-1 Hz | 1-4 Hz | >4 Hz | std within 4 s | std overall |")
    print("|---|---|---|---|---|---|---|")
    for path in args.trajs:
        q = np.load(path)["q"]
        share, wstd = spectrum(q)
        print(f"| {path} | " + " | ".join(f"{x:.3f}" for x in share) + f" | {wstd:.3f} | {q.std(0).mean():.3f} |")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plot")
    p.add_argument("ckpt", metavar="traj", help="trajectory npz")
    p.add_argument("--at", type=float, required=True, help="time in s (e.g. a drop)")
    p.add_argument("-o", "--out", default="out/e3/q.png")
    sub.add_parser("spectrum").add_argument("trajs", nargs="+")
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
    {"retrieval": cmd_retrieval, "drops": cmd_drops, "rollout": cmd_rollout, "plot": cmd_plot, "spectrum": cmd_spectrum}[args.cmd](args)


if __name__ == "__main__":
    main()
