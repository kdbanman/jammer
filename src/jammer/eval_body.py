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
    python -m jammer.eval_body sync out/e3/traj/*.npz
    python -m jammer.eval_body corpus long=a.pt short=b.pt none=c.pt --tag pilot

corpus: everything at once on the export's test split (drops from
label_drops): retrieval, the sync metrics averaged over tracks, and the
drop-aligned curves of all given checkpoints on shared axes, written to
out/e3/corpus/. rollout on export tracks takes names (--tracks) and by
default writes aux_tension from the long model's drop forecast (see
`forecast_tension`), keeping the body's stiffness as aux_stiffness.

plot: the 16 coordinates of a trajectory file around a time (a quick check
that the motion is neither flat, saturated nor jitter). spectrum: share of
motion power per frequency band and the mean within-window (4 s) std.
sync: how the motion of a trajectory file sits on its audio (see
`sync_metrics`); needs the track's signal file under --data.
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
def unroll_tracks(body, tracks, batch=16, keys=("q", "v", "stiff")):
    """Whole tracks from rest, several at a time (zero-padded to the longest
    of each batch; causal, so the padding cannot reach back). -> list of
    dicts of numpy [T, .] arrays, in the order of `tracks`."""
    order = np.argsort([len(t["fast"]) for t in tracks])
    res = [None] * len(tracks)
    for a in range(0, len(order), batch):
        idx = order[a : a + batch]
        L = max(len(tracks[i]["fast"]) for i in idx)
        fast = torch.zeros(len(idx), L, tracks[idx[0]]["fast"].shape[1])
        slow = torch.zeros(len(idx), L // 10, tracks[idx[0]]["slow"].shape[1])
        for k, i in enumerate(idx):
            n = len(tracks[i]["fast"])
            fast[k, :n] = torch.from_numpy(np.ascontiguousarray(bd.fast_of(tracks[i])))
            slow[k, : n // 10] = torch.from_numpy(np.ascontiguousarray(bd.slow_of(tracks[i])))
        out = body.unroll(fast, slow)
        for k, i in enumerate(idx):
            res[i] = {key: out[key][k, : len(tracks[i]["fast"])].numpy().copy() for key in keys}
    return res


def unroll_track(body, track):
    return unroll_tracks(body, [track], keys=("q", "v", "u", "stiff", "damp"))[0]


def _ranks(sim, cand):
    """Per anchor: rank of the true item among its candidates, InfoNCE,
    number of candidates. cand[N, N] bool, diagonal included."""
    sim = sim.masked_fill(~cand, -float("inf"))
    true = sim.diag()
    return (sim > true[:, None]).sum(1), torch.logsumexp(sim, 1) - true, cand.sum(1).float()


def _summarise(parts):
    rank, nce, n = (torch.cat(x) for x in zip(*parts))
    return dict(
        top1=(rank == 0).float().mean().item(),
        top5=(rank < 5).float().mean().item(),
        nce=nce.mean().item(),
        chance_top1=(1 / n).mean().item(),
        chance_top5=(5 / n).clamp(max=1).mean().item(),
        chance_nce=n.log().mean().item(),
        n_cand=n.mean().item(),
    )


def candidate_sets(t0, summ, k=MATCH_K):
    """Windows of one track -> {"same", "matched"}: [n, n] bool candidate
    masks (diagonal included). same: every window >= 12 s away. matched: of
    those, the k nearest by "now" summary."""
    n = len(t0)
    eye = torch.eye(n, dtype=torch.bool)
    ok = ~bd.near_mask(torch.zeros(n, dtype=torch.long), t0)
    d = torch.cdist(summ, summ).masked_fill(~ok | eye, float("inf"))
    val, idx = d.topk(min(k, n - 1), dim=1, largest=False)
    matched = torch.zeros_like(eye).scatter(1, idx, torch.isfinite(val)) | eye
    return {"same": ok, "matched": matched}


@torch.no_grad()
def retrieval(body, heads, tracks, cfg, mode="rollout", hop_s=2.0, shuffle_slow=False, seed=0, rolled=None, lags=None):
    """cfg: the checkpoint's training arguments (dict). body=None scores a
    reference checkpoint (pass its fast `lags`). rolled: precomputed
    `unroll_tracks` output for mode "rollout". Candidates are windows of the
    same track ("same", "matched"); with few windows in total (<= 3000) also
    "all" (every window of every track, same-track ones >= 12 s away).
    -> {set: {now_top1, ..., next_top1, ...}, "n": windows}."""
    heads.eval()
    g = torch.Generator().manual_seed(seed)
    delta = cfg["next_target"] == "delta"
    if shuffle_slow:
        tracks = [shifted_slow(t) for t in tracks]
    if body is not None and mode == "rollout" and rolled is None:
        rolled = unroll_tracks(body, tracks, keys=("q",))
    s_now, s_next = heads.scales()[:2]
    parts = {}
    zs, tid, t0s = [], [], []
    for i, tr in enumerate(tracks):
        gi = np.arange(0, bd.n_grid(tr), max(int(round(hop_s * FPS / bd.GRID)), 1))
        starts = bd.grid_frame(gi)
        if len(starts) < 2:
            continue
        if body is not None and mode == "rollout":
            q = torch.from_numpy(rolled[i]["q"])
            m_now, m_next = heads.observe(torch.stack([q[s : s + bd.OBS] for s in starts]), cfg["noise"], generator=g)
        else:
            m_now, m_next = [], []
            for a in range(0, len(starts), 128):
                b = bd.collate([tr], [(0, int(s)) for s in starts[a : a + 128]], 4 * FPS)
                if body is None:
                    zn, zx = heads.embed(reference_input(b, cfg["reference"], lags or tr["fast_lags"]))
                else:
                    zn, zx = heads.observe(body.unroll(b["fast"], b["slow"])["q"][:, 4 * FPS :], cfg["noise"], generator=g)
                m_now.append(zn)
                m_next.append(zx)
            m_now, m_next = torch.cat(m_now), torch.cat(m_next)
        t_now = heads.enc_now(torch.from_numpy(np.stack([bd.music_now(tr, s) for s in starts])))
        t_next = heads.enc_next(torch.from_numpy(np.stack([bd.music_next(tr, s, delta) for s in starts])))
        t0 = torch.from_numpy(starts)
        for key, cand in candidate_sets(t0, torch.from_numpy(tr["summ"][gi])).items():
            parts.setdefault((key, "now"), []).append(_ranks(s_now * m_now @ t_now.T, cand))
            parts.setdefault((key, "next"), []).append(_ranks(s_next * m_next @ t_next.T, cand))
        zs.append((m_now, m_next, t_now, t_next))
        tid += [i] * len(starts)
        t0s.append(t0)
    res = {"n": len(tid)}
    if len(tid) <= 3000:
        m_now, m_next, t_now, t_next = (torch.cat(x) for x in zip(*zs))
        cand = ~bd.near_mask(torch.tensor(tid), torch.cat(t0s))
        parts[("all", "now")] = [_ranks(s_now * m_now @ t_now.T, cand)]
        parts[("all", "next")] = [_ranks(s_next * m_next @ t_next.T, cand)]
    for (key, tgt), p in parts.items():
        res.setdefault(key, {}).update({f"{tgt}_{k}": v for k, v in _summarise(p).items()})
    return res


def load_for(ck, data=None, names=None, split="test", limit=None):
    """Tracks prepared with a checkpoint's statistics and slow variant.
    data: default the checkpoint's own. E0 glob: names=None -> the
    checkpoint's held-out tracks. Export directory: names, else a split
    (limit = fixed random subset)."""
    data = data or ck["args"]["data"]
    if os.path.isdir(data):
        raw = bd.load_export_corpus(data, ck["args"]["slow"], split, names, limit)
    else:
        names = names or ck["args"]["test"].split(",")
        raw = [bd.load_track(p) for p in sorted(glob.glob(data)) if os.path.splitext(os.path.basename(p))[0] in names]
    return bd.prepare(raw, ck["stats"])[0]


def motion_stats(o):
    """From an unrolled track: per-frame limb speed, motion energy (limb
    speed squared), mean stiffness in [0,1], pose distance from the causal
    16 s running-mean pose; each smoothed with a 0.5 s trailing mean."""
    speed = np.linalg.norm(o["v"][:, :13], axis=1)
    return {
        "limb speed": trailing_mean(speed, 0.5),
        "motion energy": trailing_mean(speed**2, 0.5),
        "stiffness (0-1)": trailing_mean(o["stiff"].mean(1), 0.5),
        "pose distance from 16 s running mean": trailing_mean(np.linalg.norm(o["q"] - trailing_mean(o["q"], 16.0), axis=1), 0.5),
    }


def drop_curves(rolled, tracks):
    """-> {quantity: [n_drops, frames]} aligned to -PRE .. +POST around drops."""
    a, b = int(PRE * FPS), int(POST * FPS)
    segs = {}
    for o, tr in zip(rolled, tracks):
        st = None
        for d in tr["drops"]:
            i = int(round(d * FPS))
            if i - a < 0 or i + b > len(tr["fast"]):
                continue
            st = st or motion_stats(o)
            for k, v in st.items():
                segs.setdefault(k, []).append(v[i - a : i + b])
    return {k: np.stack(v) for k, v in segs.items()}


def plot_drop_curves(curves, path):
    """curves: {label: drop_curves output}. Mean +- sem, shared axes.
    -> window means per label and quantity."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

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
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=130)
    return summary


def _print_retrieval(res):
    for mode, r in res.items():
        if not isinstance(r, dict):
            continue
        print(f"\n{mode}: {r['n']} windows")
        print("| negatives | target | top-1 | top-5 | InfoNCE | chance top-1 / top-5 / NCE |")
        print("|---|---|---|---|---|---|")
        for key in ("all", "same", "matched"):
            for tgt in ("now", "next"):
                if key not in r:
                    continue
                m = lambda k: r[key][f"{tgt}_{k}"]
                print(
                    f"| {key} | {tgt} | {m('top1'):.3f} | {m('top5'):.3f} | {m('nce'):.2f} | "
                    f"{m('chance_top1'):.3f} / {m('chance_top5'):.3f} / {m('chance_nce'):.2f} |"
                )


def cmd_retrieval(args):
    body, heads, ck = load_ckpt(args.ckpt)
    tracks = load_for(ck, args.data, args.tracks and args.tracks.split(","))
    res = {"ckpt": args.ckpt, "step": ck["step"], "tracks": [t["name"] for t in tracks]}
    cfg = ck["args"]
    if body is None:
        res["reference_" + cfg["reference"]] = retrieval(None, heads, tracks, cfg, lags=ck["fast_lags"])
    else:
        for mode in ("rollout", "burnin"):
            res[mode] = retrieval(body, heads, tracks, cfg, mode=mode)
        if cfg["slow"] != "none":
            res["rollout_shifted_slow"] = retrieval(body, heads, tracks, cfg, shuffle_slow=True)
    _print_retrieval(res)
    out = args.out or os.path.splitext(args.ckpt)[0].replace("/ckpt/", "/") + ".retrieval.json"
    json.dump(res, open(out, "w"), indent=1)
    print("wrote", out)


def cmd_drops(args):
    curves = {}
    for spec in args.ckpts:
        label, path = spec.split("=", 1)
        body, _, ck = load_ckpt(path)
        tracks = load_for(ck, args.data, args.tracks and args.tracks.split(","))
        curves[label] = drop_curves(unroll_tracks(body, tracks), tracks)
    summary = plot_drop_curves(curves, args.out)
    json.dump(summary, open(os.path.splitext(args.out)[0] + ".json", "w"), indent=1)
    print(json.dumps(summary, indent=1))
    print("wrote", args.out)


SYNC_COLS = ("lag_s", "xcorr_peak", "drop_energy_ratio", "beat_share", "onset_beat_share", "loud_corr")


def cmd_corpus(args):
    """Retrieval, sync metrics and drop-aligned curves on the export's test
    split for several checkpoints."""
    os.makedirs(args.out, exist_ok=True)
    curves, table = {}, {}
    for spec in args.ckpts:
        label, path = spec.split("=", 1)
        body, heads, ck = load_ckpt(path)
        tracks = load_for(ck, args.data, split=args.split, limit=args.limit)
        rolled = unroll_tracks(body, tracks)
        r = {"step": ck["step"], "tracks": len(tracks), "drops": sum(len(t["drops"]) for t in tracks)}
        r["retrieval"] = retrieval(body, heads, tracks, ck["args"], rolled=rolled)
        # as trained (4 s from rest before each window): differs from the rollout if the body drifts
        r["retrieval_burnin"] = retrieval(body, heads, tracks, ck["args"], mode="burnin")
        if ck["args"]["slow"] != "none":
            r["retrieval_shifted_slow"] = retrieval(body, heads, tracks, ck["args"], shuffle_slow=True)
        sync = []
        for o, tr in zip(rolled, tracks):
            f = bd.fast_of(tr)
            sync.append(sync_metrics(o["q"], f[:, bd.FLUX_COL], f[:, bd.N_DESC], tr["drops"]))
        r["sync"] = {c: float(np.nanmean([x[c] for x in sync])) for c in SYNC_COLS}
        r["sync"]["lag_s_median"] = float(np.median([x["lag_s"] for x in sync]))
        r["sync"]["drop_energy_ratio"] = float(np.exp(np.nanmean(np.log([x["drop_energy_ratio"] for x in sync]))))
        q = np.concatenate([o["q"] for o in rolled])
        r["q_abs_max"], r["q_std_within_4s"] = float(np.abs(q).max()), spectrum(q)[1]
        r["spectrum"] = [float(x) for x in np.mean([spectrum(o["q"])[0] for o in rolled], 0)]
        curves[label], table[label] = drop_curves(rolled, tracks), r
        _print_retrieval({label + " rollout": r["retrieval"], label + " burn-in": r["retrieval_burnin"]})
        print(label, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r["sync"].items()}))
    table["drop_windows"] = plot_drop_curves(curves, os.path.join(args.out, f"drop_aligned_{args.tag}.png"))
    json.dump(table, open(os.path.join(args.out, f"eval_{args.tag}.json"), "w"), indent=1)
    print("wrote", os.path.join(args.out, f"drop_aligned_{args.tag}.png"))


def tension_scaling(root):
    """Fixed corpus-level range for the forecast tension: the 50th and 99.5th
    percentile, over a fixed sample of 300 train-split tracks, of the 0.4 s
    smoothed P(drop within 8 s). Uses no labels. Cached under <root>/cache."""
    path = os.path.join(root, "cache", "tension.json")
    if not os.path.exists(path):
        index = [t for t in bd.export_index(root) if t["split"] == "train"]
        keep = np.random.default_rng(0).choice(len(index), min(300, len(index)), replace=False)
        p = np.concatenate([_p_drop8(np.load(os.path.join(root, "tracks", index[i]["name"] + ".npz"))["long_pdrop"]) for i in keep])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        json.dump(dict(lo=float(np.percentile(p, 50)), hi=float(np.percentile(p, 99.5))), open(path, "w"))
    return json.load(open(path))


def _p_drop8(pdrop):
    """long_pdrop[T5, 6] -> P(a drop within the next 8 s) per 5 Hz row: the
    four windows up to 8 s combined as 1 - prod(1 - p), then a causal 0.4 s
    (2-row) trailing mean."""
    p = 1 - np.prod(1 - np.clip(pdrop[:, :4].astype(np.float64), 0, 1), axis=1)
    return trailing_mean(p, 0.4, fr=5)


def forecast_tension(root, key, n_frames):
    """aux_tension in [0,1] at 50 Hz from the long model's drop forecast. Row
    t of the export may be shown from (t + 1) * 0.2 s, so frame f holds row
    f // 10 - 1 (0 before the first row is available)."""
    s = tension_scaling(root)
    p = _p_drop8(np.load(os.path.join(root, "tracks", key + ".npz"))["long_pdrop"])
    x = np.clip((p - s["lo"]) / (s["hi"] - s["lo"]), 0, 1)
    row = np.arange(n_frames) // 10 - 1
    return np.where(row >= 0, x[np.clip(row, 0, len(x) - 1)], 0.0).astype(np.float32)


def cmd_rollout(args):
    body, _, ck = load_ckpt(args.ckpt)
    os.makedirs(args.out, exist_ok=True)
    data = args.data or ck["args"]["data"]
    for tr in load_for(ck, data, args.tracks and args.tracks.split(",")):
        q, stiffness, effort = rollout_stream(body, bd.fast_of(tr), bd.slow_of(tr))
        forecast = args.tension == "forecast" and "key" in tr
        tension = forecast_tension(data, tr["key"], len(q)) if forecast else stiffness
        path = os.path.join(args.out, tr["name"] + ".npz")
        # audio_lag_s: the body hears the audio this late (the acoustic
        # columns' availability lag), so playback should delay the audio by
        # as much to line the two up
        np.savez(
            path, q=q, fps=FPS, name=tr["name"], aux_tension=tension, aux_stiffness=stiffness, aux_effort=effort,
            audio_lag_s=min(body.fast_lags) / FPS, tension_source="forecast" if forecast else "stiffness",
        )
        print(f"wrote {path}  q{q.shape} |q| max {np.abs(q).max():.2f} std {q.std(0).mean():.2f} tension mean {tension.mean():.2f}")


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
    for k, col in zip([k for k in ("aux_tension", "aux_stiffness", "aux_effort") if k in d.files], COLORS):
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


def _centred_mean(x, n):
    return np.convolve(x, np.ones(n) / n, mode="same")


def _beat_share(x, f_beat, fps):
    """Share of the power of x (mean removed) within +-5 % of the beat
    frequency, its half and its double."""
    P = np.abs(np.fft.rfft(x - x.mean())) ** 2
    f = np.fft.rfftfreq(len(x), 1 / fps)
    near = np.zeros(len(f), bool)
    for m in (0.5, 1, 2):
        near |= np.abs(f - m * f_beat) <= 0.05 * m * f_beat
    return float(P[near].sum() / P[1:].sum())


def sync_metrics(q, onset, loud, drops, fps=FPS):
    """Motion against audio (analysis only, non-causal). q[T,16]; onset[T]
    onset strength; loud[T] loudness (dB-like); drops in s.

    lag_s, xcorr_peak: lag at the peak of the cross-correlation (within
        +-1 s) between the limb-speed accent and the onset accent, each
        being the signal minus its centred 0.5 s mean. Positive = movement
        after sound (beat-period aliases resolved towards 0). The
        trajectory's own audio_lag_s (0.12) is not
        subtracted.
    drop_energy_ratio: geometric mean over drops of mean motion energy
        (squared limb speed) in the 4 s after / the 4 s before.
    beat_share: share of limb-speed power at the beat frequency, half and
        double (+-5 %); tempo from the onset autocorrelation peak within
        0.3-1.0 s. onset_beat_share: the same for the onset strength.
    loud_corr: correlation of 2 s-smoothed motion energy and loudness."""
    T = min(len(q), len(onset))
    speed = np.r_[0.0, np.linalg.norm(np.diff(q[:T, :13], axis=0), axis=1) * fps]
    onset, loud = onset[:T].astype(np.float64), loud[:T].astype(np.float64)
    z = lambda x: (x - x.mean()) / (x.std() + 1e-12)
    n = int(0.5 * fps)
    a, o = z(speed - _centred_mean(speed, n)), z(onset - _centred_mean(onset, n))
    L = int(fps)
    lags = np.arange(-L, L + 1)
    xc = np.array([np.mean(a[L + k : T - L + k] * o[L : T - L]) for k in lags])
    # music is periodic, so the correlation has near-equal peaks one beat
    # apart: of the lags within 5 % of the maximum, report the one nearest 0
    top = np.flatnonzero(xc >= xc.max() - 0.05 * abs(xc.max()))
    k = int(top[np.abs(lags[top]).argmin()])
    oz = z(onset)
    ac = np.array([np.mean(oz[j:] * oz[: T - j]) for j in range(int(1.0 * fps) + 2)])
    lo = int(0.3 * fps)
    seg = ac[lo : int(1.0 * fps) + 1]
    j = lo + int(np.flatnonzero(seg >= seg.max() - 0.05 * abs(seg.max()))[0])  # shortest of near-equal periods
    den = ac[j - 1] - 2 * ac[j] + ac[j + 1]
    period = (j + (0.5 * (ac[j - 1] - ac[j + 1]) / den if den < 0 else 0.0)) / fps
    energy = speed**2
    w = int(4 * fps)
    ratios = [energy[i : i + w].mean() / energy[i - w : i].mean() for i in (int(round(d * fps)) for d in drops) if i - w >= 0 and i + w <= T]
    m = int(2 * fps)
    return dict(
        lag_s=float(lags[k] / fps),
        xcorr_peak=float(xc[k]),
        drop_energy_ratio=float(np.exp(np.mean(np.log(ratios)))) if ratios else float("nan"),
        bpm=60 / period,
        beat_share=_beat_share(speed, 1 / period, fps),
        onset_beat_share=_beat_share(onset, 1 / period, fps),
        loud_corr=float(np.corrcoef(_centred_mean(energy, m), _centred_mean(loud, m))[0, 1]),
    )


def cmd_sync(args):
    raw = {os.path.splitext(os.path.basename(p))[0]: p for p in sorted(glob.glob(args.data))}
    print("| trajectory | lag (s) | xcorr peak | energy after/before drop | beat share | (onsets) | corr with loudness | bpm |")
    print("|---|---|---|---|---|---|---|---|")
    res = {}
    for path in args.trajs:
        d = np.load(path)
        tr = bd.load_track(raw[str(d["name"])])
        # raw fast columns: the last descriptor dimension is flux (onset strength), then loudness
        r = sync_metrics(d["q"], tr["fast"][:, bd.FLUX_COL], tr["fast"][:, bd.N_DESC], tr["drops"], float(d["fps"]))
        res[path] = r
        print(f"| {path} | {r['lag_s']:+.2f} | " + " | ".join(f"{r[c]:.3f}" for c in SYNC_COLS[1:]) + f" | {r['bpm']:.1f} |")
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plot")
    p.add_argument("ckpt", metavar="traj", help="trajectory npz")
    p.add_argument("--at", type=float, required=True, help="time in s (e.g. a drop)")
    p.add_argument("-o", "--out", default="out/e3/q.png")
    sub.add_parser("spectrum").add_argument("trajs", nargs="+")
    p = sub.add_parser("sync")
    p.add_argument("trajs", nargs="+")
    p.add_argument("--data", default="data/signals/*.npz")
    p.add_argument("-o", "--out", default=None)
    p = sub.add_parser("corpus")
    p.add_argument("ckpts", nargs="+", help="label=checkpoint")
    p.add_argument("--data", default=None)
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=None, help="fixed random subset of the split")
    p.add_argument("--tag", default="pilot")
    p.add_argument("-o", "--out", default="out/e3/corpus")
    for name in ("retrieval", "drops", "rollout"):
        p = sub.add_parser(name)
        p.add_argument("--data", default=None, help="default: the checkpoint's own")
        if name == "rollout":
            p.add_argument("--tension", choices=["forecast", "stiffness"], default="forecast",
                           help="aux_tension source; forecast needs export tracks")
        p.add_argument("--tracks", default=None, help="comma-separated names (default: the checkpoint's held-out tracks)")
        if name == "drops":
            p.add_argument("ckpts", nargs="+", help="label=checkpoint")
            p.add_argument("-o", "--out", default="out/e3/drops.png")
        else:
            p.add_argument("ckpt")
            p.add_argument("-o", "--out", default="out/e3/traj" if name == "rollout" else None)
    args = ap.parse_args()
    torch.set_num_threads(1)  # tiny per-frame tensors: more threads are slower (and fight concurrent runs)
    {"retrieval": cmd_retrieval, "drops": cmd_drops, "rollout": cmd_rollout, "plot": cmd_plot, "spectrum": cmd_spectrum, "sync": cmd_sync, "corpus": cmd_corpus}[args.cmd](args)


if __name__ == "__main__":
    main()
