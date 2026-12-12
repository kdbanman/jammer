"""Stage 2b: analysis labels from the saved features.

    modal run cloud/labels.py::inspect --n 12     # PNGs + detector stats to out/labels/
    modal run cloud/labels.py::main               # labels/<name>.npz for every track"""

import os

import modal

app = modal.App("jammer-labels")
vol = modal.Volume.from_name("jammer-data")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("numpy", "scipy", "librosa", "matplotlib")
    .add_local_dir("src/jammer", "/root/jammer")
)


def names_on_volume():
    n = sorted(f[:-4] for f in os.listdir("/data/feat5") if f.endswith(".npz"))
    return n + sorted("case/" + f[:-4] for f in os.listdir("/data/feat5/case") if f.endswith(".npz"))


def label(name):
    import numpy as np
    from jammer import labels as L

    low50 = np.load(f"/data/feat50/{name}.npz")["lowband"]
    tr = dict(np.load(f"/data/feat5/{name}.npz"))
    return {"drops": np.array(L.detect_drops(low50), np.float32), "build": L.detect_builds(tr),
            "pairs": L.repeat_pairs(tr["logmel"])}, tr, low50


def summary(labs, trs):
    """Counts over tracks: drops, build segments, and how they relate."""
    import numpy as np
    from jammer import labels as L

    n_drop = n_seg = n_res = n_cov = n_pairs = 0
    steps = fire = 0
    for lab, tr in zip(labs, trs):
        segs = L.segments(lab["build"])
        d = lab["drops"]
        n_drop += len(d)
        n_seg += len(segs)
        n_pairs += len(lab["pairs"])
        # a segment resolves if a drop lands between its start and 8 s after its end
        n_res += sum(any(s / 5 < x <= e / 5 + 8 for x in d) for s, e in segs)
        # a drop is covered if the detector fired at some point in the 8 s before it
        n_cov += sum(bool(lab["build"][max(int(x * 5) - 40, 0) : int(x * 5)].any()) for x in d)
        steps += len(lab["build"])
        fire += int(lab["build"].sum())
    return {"tracks": len(labs), "drops": n_drop, "tracks_with_drop": sum(len(l["drops"]) > 0 for l in labs),
            "build_segments": n_seg, "segments_resolving": n_res, "drops_covered": n_cov,
            "fire_fraction": fire / max(steps, 1), "repeat_pairs": n_pairs,
            "tracks_with_pair": sum(len(l["pairs"]) > 0 for l in labs)}


@app.function(image=image, volumes={"/data": vol}, timeout=3600, cpu=8, memory=8192)
def inspect_remote(n=12, stats_n=300):
    import io
    from concurrent.futures import ThreadPoolExecutor

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from jammer import analysis as A, labels as L

    names = names_on_volume()
    case = [x for x in names if x.startswith("case/")]
    rest = [x for x in names if not x.startswith("case/")]
    pick = case + rest[:: max(len(rest) // n, 1)][:n]
    pngs = {}
    for name in pick:
        lab, tr, low50 = label(name)
        t5 = (np.arange(len(tr["lowband"])) + 1) / 5
        fig, ax = plt.subplots(3, 1, figsize=(14, 6), sharex=True, constrained_layout=True)
        x = np.maximum(low50, np.percentile(low50, 90) - 40)
        ax[0].plot(np.arange(len(x)) / 50, A.smooth(x, 1.0), lw=0.8, color="#2a6fbb")
        ax[0].set_ylabel("low band dB (1 s)")
        ax[1].plot(t5, tr["logmel"][:, 40:].mean(1), lw=0.8, color="#c2410c", label="upper bands dB")
        ax[1].plot(t5, tr["rms_db"], lw=0.8, color="#555", label="rms dB")
        ax[1].legend(fontsize=7, loc="lower right")
        ax[2].plot(t5, L.trailing(tr["flux"], 10), lw=0.8, color="#2f9e6e")
        ax[2].set_ylabel("flux (2 s)")
        old = A.detect_drops(low50)
        for a in ax:
            for d in lab["drops"]:
                a.axvline(d, color="black", lw=1.2)
            for d in old:
                a.axvline(d, color="red", lw=0.8, ls=":")
            for s, e in L.segments(lab["build"]):
                a.axvspan(s / 5, e / 5, color="#f5c518", alpha=0.35, lw=0)
            for i, j, sp, _, _ in lab["pairs"]:
                a.axvspan(i, i + sp, ymin=0.92, color="#8e4fbf", alpha=0.6, lw=0)
                a.axvspan(j, j + sp, ymin=0.92, color="#8e4fbf", alpha=0.6, lw=0)
        ax[0].set_title(f"{name}: black = drops, red dotted = E0 detector, yellow = build detector, purple = repeat pairs", fontsize=9)
        buf = io.BytesIO()
        fig.savefig(buf, dpi=70)
        plt.close(fig)
        pngs[name.replace("/", "_")] = buf.getvalue()
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(label, rest[:: max(len(rest) // stats_n, 1)][:stats_n]))
    return pngs, summary([r[0] for r in res], [r[1] for r in res])


def label_chunk(names):
    import numpy as np

    out = []
    for name in names:
        path = f"/data/labels/{name}.npz"
        if os.path.exists(path):
            lab = dict(np.load(path))
        else:
            lab, _, _ = label(name)
            np.savez(path, **lab)
        out.append((lab, None))
    return out


@app.function(image=image, volumes={"/data": vol}, timeout=3600, cpu=8, memory=8192)
def run_all():
    import json
    from concurrent.futures import ThreadPoolExecutor

    os.makedirs("/data/labels/case", exist_ok=True)
    names = names_on_volume()
    with ThreadPoolExecutor(8) as ex:
        res = [r for c in ex.map(label_chunk, [names[i::8] for i in range(8)]) for r in c]
    s = {k: float(v) if isinstance(v, float) else int(v) for k, v in summary([r[0] for r in res], [None] * len(res)).items()}
    with open("/data/labels.json", "w") as f:
        json.dump(s, f)
    vol.commit()
    return s


@app.local_entrypoint()
def inspect(n: int = 12, stats_n: int = 300):
    pngs, s = inspect_remote.remote(n, stats_n)
    os.makedirs("out/labels", exist_ok=True)
    for k, v in pngs.items():
        open(f"out/labels/{k}.png", "wb").write(v)
    print(s)


@app.local_entrypoint()
def main():
    print(run_all.remote())
