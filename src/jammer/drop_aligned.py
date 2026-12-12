"""python -m jammer.drop_aligned data/signals/*.npz -o out/e0/drop_aligned.png

Event-aligned averages around detected drops (-20 s .. +10 s), pooled over
tracks. Every signal is smoothed with a 0.5 s causal trailing mean and
z-scored within its track, so all panels share one y scale. Also prints the
per-track correlations of the LM signals with the acoustic features and a
table of window means (markdown), and writes them to <out stem>.json.

Residuals: per track, ordinary least squares of the smoothed LM signal on the
smoothed causal acoustic features at the same instant (RMS dB, spectral flux,
low-band dB, spectral centroid) plus an intercept; the residual is what the
acoustic features of the moment do not explain linearly."""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .analysis import centroid, detect_drops, smooth

PRE, POST, SM = 20.0, 10.0, 0.5
WINDOWS = [(-20, -16), (-16, -8), (-8, -4), (-4, -1), (-1, 0), (0, 1), (1, 5), (5, 10)]
PANELS = [
    ("causal acoustic features", ["RMS loudness", "low band", "spectral flux", "centroid"]),
    ("LM: total surprise and entropy (4 codebooks)", ["surprise", "entropy"]),
    ("LM: codebook 1 vs codebooks 2-4", ["surprise cb1", "surprise cb2-4", "entropy cb1", "entropy cb2-4"]),
    ("LM residuals after regressing out the acoustic features (per track)", ["surprise resid", "entropy resid", "surprise cb1 resid", "entropy cb1 resid"]),
]
COLORS = ["#2a6fbb", "#c2410c", "#2f9e6e", "#8e4fbf"]


def z(x):
    return (x - x.mean()) / (x.std() + 1e-12)


def track_signals(d):
    fr = float(d["frame_rate"])
    s = lambda x: smooth(x, SM, fr)
    ac = {
        "RMS loudness": s(20 * np.log10(d["rms"] + 1e-5)),
        "low band": s(np.maximum(d["lowband"], np.percentile(d["lowband"], 90) - 40)),
        "spectral flux": s(d["flux"]),
        "centroid": s(centroid(d["logmel"])),
    }
    lm = {
        "surprise": s(d["nll"].sum(1)),
        "entropy": s(d["entropy"].sum(1)),
        "surprise cb1": s(d["nll"][:, 0]),
        "surprise cb2-4": s(d["nll"][:, 1:].sum(1)),
        "entropy cb1": s(d["entropy"][:, 0]),
        "entropy cb2-4": s(d["entropy"][:, 1:].sum(1)),
    }
    X = np.column_stack([np.ones(len(d["rms"]))] + [z(v) for v in ac.values()])
    out, r2 = {}, {}
    for k, v in {**ac, **lm}.items():
        out[k] = z(v)
    for k in ("surprise", "entropy", "surprise cb1", "entropy cb1"):
        y = z(lm[k])
        res = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
        r2[k] = float(1 - res.var() / y.var())
        out[k + " resid"] = res  # in units of the original signal's sd
    corr = {f"{a} ~ {b}": float(np.corrcoef(out[a], out[b])[0, 1])
            for a in ("surprise", "entropy") for b in ("RMS loudness", "spectral flux", "low band")}
    return out, corr, r2, fr


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("npz", nargs="+")
    p.add_argument("-o", "--out", required=True)
    a = p.parse_args()

    n0, n1 = int(PRE * 50), int(POST * 50)
    tt = np.arange(-n0, n1) / 50
    segs, stats = {}, {"tracks": {}}
    for path in sorted(a.npz):
        d = np.load(path)
        name = os.path.splitext(os.path.basename(path))[0]
        sig, corr, r2, fr = track_signals(d)
        drops = detect_drops(d["lowband"], fr)
        stats["tracks"][name] = {"drops_s": drops, "corr": corr, "r2_acoustic": r2}
        for x in drops:
            i = int(round(x * fr))
            for k, v in sig.items():
                seg = np.full(n0 + n1, np.nan)
                lo, hi = max(i - n0, 0), min(i + n1, len(v))
                seg[lo - (i - n0) : hi - (i - n0)] = v[lo:hi]
                segs.setdefault(k, []).append(seg)
    segs = {k: np.array(v) for k, v in segs.items()}
    n = len(next(iter(segs.values())))

    fig, ax = plt.subplots(len(PANELS), 1, figsize=(11, 13), sharex=True, sharey=True, constrained_layout=True)
    for axi, (title, keys) in zip(ax, PANELS):
        for k, c in zip(keys, COLORS):
            m = np.nanmean(segs[k], 0)
            se = np.nanstd(segs[k], 0) / np.sqrt(np.sum(~np.isnan(segs[k]), 0))
            axi.plot(tt, m, color=c, lw=1.6, label=k)
            axi.fill_between(tt, m - se, m + se, color=c, alpha=0.2, lw=0)
        axi.axvline(0, color="black", lw=1, ls="--")
        axi.axhline(0, color="black", lw=0.5)
        axi.set_title(title, loc="left")
        axi.set_ylabel("z (per track)")
        axi.legend(loc="upper left", ncol=2, fontsize=9)
        axi.grid(alpha=0.25)
    ax[-1].set_xlabel("time relative to detected drop (s)")
    ax[-1].set_xticks(np.arange(-20, 11, 2))
    fig.suptitle(f"Drop-aligned mean ± sem over {n} drops in {len(a.npz)} tracks "
                 f"({SM} s causal smoothing; drops detected non-causally)", fontsize=11)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=200)

    table = {}
    print(f"\n{n} drops. Mean z (sem over drops) per window [s]:\n")
    print("| signal | " + " | ".join(f"{lo}..{hi}" for lo, hi in WINDOWS) + " |")
    print("|---|" + "---|" * len(WINDOWS))
    for _, keys in PANELS:
        for k in keys:
            row = []
            for lo, hi in WINDOWS:
                w = np.nanmean(segs[k][:, (tt >= lo) & (tt < hi)], 1)
                row.append((float(np.nanmean(w)), float(np.nanstd(w) / np.sqrt(np.sum(~np.isnan(w))))))
            table[k] = row
            print(f"| {k} | " + " | ".join(f"{m:+.2f} ({s:.2f})" for m, s in row) + " |")
    stats["windows_s"] = WINDOWS
    stats["window_mean_sem"] = table
    print("\nper-track correlations (0.5 s smoothed) and R2 of the acoustic regression:")
    for name, s in stats["tracks"].items():
        print(f"  {name}: drops {s['drops_s']}")
        print("    " + ", ".join(f"{k} {v:+.2f}" for k, v in s["corr"].items()))
        print("    R2: " + ", ".join(f"{k} {v:.2f}" for k, v in s["r2_acoustic"].items()))
    with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
        json.dump(stats, f, indent=1)


if __name__ == "__main__":
    main()
