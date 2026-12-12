"""python -m jammer.plot_signals data/signals/<name>.npz -o out/e0/<name>.png

One tall figure per track. Smoothing is causal (trailing mean). The drop
markers and the novelty panel look into the future and are analysis aids only.
Drop times are also written to <npz stem>.drops.json next to the npz."""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .analysis import detect_drops, novelty, smooth

RAW, FAST, SLOW = "#b8bcc4", "#2a6fbb", "#c2410c"
CB = ["#2a6fbb", "#c2410c", "#2f9e6e", "#8e4fbf"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("npz")
    p.add_argument("-o", "--out", required=True)
    a = p.parse_args()

    d = np.load(a.npz)
    fr = float(d["frame_rate"])
    T = len(d["nll"])
    t = np.arange(T) / fr
    name = os.path.splitext(os.path.basename(a.npz))[0]
    drops = detect_drops(d["lowband"], fr)
    with open(os.path.splitext(a.npz)[0] + ".drops.json", "w") as f:
        json.dump({"track": name, "drops_s": drops, "method": "non-causal low-band jump, see jammer.analysis.detect_drops"}, f)

    fig, ax = plt.subplots(6, 1, figsize=(15, 15), sharex=True, height_ratios=[1.3, 1, 1.2, 1.2, 1.2, 1], constrained_layout=True)

    lm = d["logmel"].T
    ax[0].imshow(lm, origin="lower", aspect="auto", extent=[0, T / fr, 0, lm.shape[0]], cmap="magma",
                 vmin=np.percentile(lm, 99.5) - 70, vmax=np.percentile(lm, 99.5), interpolation="nearest")
    ax[0].set_ylabel("mel band")
    ax[0].set_title(f"{name} — log-mel spectrogram (64 bands, 0–16 kHz)", loc="left")

    rms_db = 20 * np.log10(d["rms"] + 1e-5)
    ax[1].plot(t, smooth(rms_db, 0.5), color=FAST, lw=1, label="RMS loudness (dB, 0.5 s)")
    ax[1].set_ylabel("RMS dB")
    ax[1].set_ylim(np.percentile(rms_db, 99) - 40, np.percentile(rms_db, 99) + 3)
    r = ax[1].twinx()
    low = smooth(d["lowband"], 0.5)
    r.plot(t, low, color=SLOW, lw=1, label="low band <150 Hz (dB, 0.5 s)")
    r.set_ylim(np.percentile(low, 99) - 50, np.percentile(low, 99) + 3)
    r.set_ylabel("low-band dB")
    h1, l1 = ax[1].get_legend_handles_labels()
    h2, l2 = r.get_legend_handles_labels()
    ax[1].legend(h1 + h2, l1 + l2, loc="lower right", bbox_to_anchor=(1, 1), ncol=2, fontsize=9, frameon=False)
    ax[1].set_title("loudness and low-band energy", loc="left")

    for axi, key, label in ((ax[2], "nll", "surprise"), (ax[3], "entropy", "entropy")):
        x = d[key].sum(1)
        axi.plot(t, x, color=RAW, lw=0.4, label="raw (50 Hz)")
        axi.plot(t, smooth(x, 0.5), color=FAST, lw=1, label="0.5 s")
        axi.plot(t, smooth(x, 4.0), color=SLOW, lw=1.8, label="4 s")
        axi.set_ylim(0, np.percentile(x, 99.5) * 1.05)
        axi.set_ylabel("nats / frame")
        axi.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=3, fontsize=9, frameon=False)
        axi.set_title(f"total {label} (sum over 4 codebooks; causal trailing means)", loc="left")

    s = smooth(d["nll"], 2.0)
    for k in range(s.shape[1]):
        ax[4].plot(t, s[:, k], color=CB[k], lw=1.1, label=f"codebook {k + 1}")
    ax[4].set_ylabel("nats")
    ax[4].set_ylim(0, None)
    ax[4].legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=4, fontsize=9, frameon=False)
    ax[4].set_title("surprise per codebook (2 s causal trailing mean)", loc="left")

    hk = f"hidden_l{int(d['hidden_layers'].max())}"
    ax[5].plot(t, novelty(d[hk], 4.0, fr), color="#333333", lw=1.1)
    ax[5].set_ylabel("cosine distance")
    ax[5].set_title(f"NON-CAUSAL analysis aid: distance between mean {hk} of previous 4 s and next 4 s", loc="left")
    ax[5].set_xlabel("time (s)")

    for i, axi in enumerate(ax):
        for x in drops:
            axi.axvline(x, color="white" if i == 0 else "black", lw=1, ls="--", alpha=0.8)
        axi.set_xlim(0, T / fr)
        axi.grid(alpha=0.25, axis="x")
    ax[0].grid(False)
    for x in drops:
        ax[1].annotate(f"{x:.0f}s", (x, 1.0), xycoords=("data", "axes fraction"), xytext=(2, -11),
                       textcoords="offset points", fontsize=8)
    ax[5].set_xticks(np.arange(0, T / fr, 20))
    fig.text(0.995, 0.002, "dashed lines: candidate drops (non-causal low-band detector, analysis only)", ha="right", fontsize=8)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=200)
    print(f"{a.out}: drops at {[float(x) for x in drops]}")


if __name__ == "__main__":
    main()
