"""Stage 3 evaluation on the test split.

    modal run cloud/evaluate.py     # out/e1e2/results.json, docs/img/e1e2_*.png"""

import json
import os

import modal

app = modal.App("jammer-evaluate")
vol = modal.Volume.from_name("jammer-data")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.5.1", "numpy", "scipy", "librosa", "matplotlib")
    .add_local_dir("src/jammer", "/root/jammer")
)


def with_labels(tracks):
    import numpy as np
    from jammer.pooled import shift

    for t in tracks:
        lab = np.load(f"/data/labels/{t['name']}.npz")
        t["build"] = shift(lab["build"])  # as available at each forecast step
        t["pairs"] = lab["pairs"]
    return tracks


def load_preds(run, names):
    import numpy as np

    p = np.load(f"/data/runs/{run}/pred.npz")
    off = dict(zip(p["names"].tolist(), np.r_[0, np.cumsum(p["n"])[:-1]].tolist()))
    n = dict(zip(p["names"].tolist(), p["n"].tolist()))
    return [tuple(p[k][off[x] : off[x] + n[x]] for k in ("mu", "logvar", "logit")) for x in names]


@app.function(image=image, volumes={"/data": vol}, timeout=2 * 3600, cpu=8, memory=32768)
def evaluate_remote(seeds=(0, 1, 2), B=1000):
    import io

    import matplotlib
    matplotlib.use("Agg")
    from jammer import evaluate as E
    from jammer.pack import load_tracks

    tracks = with_labels(load_tracks("/data/pack", False, splits=("test", "case")))
    test = [t for t in tracks if t["split"] == "test"]
    case = [t for t in tracks if t["split"] == "case"]
    runs = {m: [s for s in seeds if os.path.exists(f"/data/runs/{m}_s{s}/pred.npz")] for m in E.MODELS}
    preds = {m: [load_preds(f"{m}_s{s}", [t["name"] for t in test]) for s in ss] for m, ss in runs.items() if ss}
    res = E.evaluate(test, preds, B)
    res["training"] = {f"{m}_s{s}": {k: v for k, v in json.load(open(f"/data/runs/{m}_s{s}/log.json")).items() if k != "log"}
                       for m, ss in runs.items() for s in ss}
    res["case"] = {"aligned": E.aligned(case, {m: [load_preds(f"{m}_s{s}", [t["name"] for t in case]) for s in ss]
                                              for m, ss in runs.items() if ss})}
    pngs = {}

    def grab(f, *a, **k):
        f(*a, "/tmp/f.png", **k)
        return open("/tmp/f.png", "rb").read()

    pngs["e1e2_scores"] = grab(E.fig_scores, res)
    pngs["e1e2_drop_aligned"] = grab(E.fig_aligned, res)
    first = {m: ss[0] for m, ss in runs.items() if ss}
    for t in case:
        if t["name"] in ("case/blokone_the_storm", "case/redmann_scorpion"):
            p = {m: load_preds(f"{m}_s{s}", [t["name"]])[0] for m, s in first.items()}
            pngs["e1e2_" + t["name"].replace("/", "_")] = grab(E.fig_track, t, p, title=t["name"])
    os.makedirs("/data/results", exist_ok=True)
    json.dump(res, open("/data/results/e1e2.json", "w"))
    vol.commit()
    return res, pngs


def drop_phase(meta, index):
    """Where drops fall on the bar grid of clean-grid tracks (all splits)."""
    import numpy as np

    bars = [np.array(m["drop_bars"]) for m in meta.values() if m.get("clean") and m.get("drop_bars")]
    allb = np.concatenate(bars)
    gaps = np.concatenate([np.diff(b) for b in bars if len(b) > 1])
    out = {"clean_tracks": sum(1 for m in meta.values() if m.get("clean")), "tracks": len(meta), "drops": int(len(allb)),
           "on_downbeat_within_eighth_bar": float((np.abs(allb - np.round(allb)) <= 0.125).mean()), "chance_downbeat": 0.25,
           "gaps_between_drops": int(len(gaps))}
    for n in (4, 8, 16, 32):
        out[f"mod{n}_since_first_downbeat"] = float((np.round(allb) % n == 0).mean())
        out[f"mod{n}_since_previous_drop"] = float((np.round(gaps) % n == 0).mean())
        out[f"mod{n}_chance"] = 1 / n
    out["hist_mod8"] = np.bincount(np.round(allb).astype(int) % 8, minlength=8).tolist()
    out["hist_mod16"] = np.bincount(np.round(allb).astype(int) % 16, minlength=16).tolist()
    out["hist_gap_mod8"] = np.bincount(np.round(gaps).astype(int) % 8, minlength=8).tolist()
    return out


@app.function(image=image, volumes={"/data": vol}, timeout=2 * 3600, cpu=8, memory=32768)
def grid_remote(seeds=(0, 1, 2), B=1000):
    """Stage 5: grid vs no-grid models on the clean-grid test tracks."""
    from jammer import evaluate as E
    from jammer.pack import load_tracks

    meta = json.load(open("/data/pack/grid_meta.json"))
    test = [t for t in with_labels(load_tracks("/data/pack", False, splits=("test",), grid=True)) if t["grid"]["clean"]]
    E.MODELS = ["A-short", "A-short+grid", "L-short", "L-short+grid", "A-long", "A-long+grid", "L-long", "L-long+grid"]
    E.PAIRS = [("A-short+grid", "A-short"), ("L-short+grid", "L-short"), ("A-long+grid", "A-long"), ("L-long+grid", "L-long")]
    runs = {m: [s for s in seeds if os.path.exists(f"/data/runs/{m}_s{s}/pred.npz")] for m in E.MODELS}
    preds = {m: [load_preds(f"{m}_s{s}", [t["name"] for t in test]) for s in ss] for m, ss in runs.items() if ss}
    res = E.evaluate(test, preds, B)
    res.pop("aligned")
    res["drop_phase"] = drop_phase(meta, None)
    res["training"] = {f"{m}_s{s}": {k: v for k, v in json.load(open(f"/data/runs/{m}_s{s}/log.json")).items() if k != "log"}
                       for m, ss in runs.items() for s in ss if "+grid" in m}
    json.dump(res, open("/data/results/e1e2_grid.json", "w"))
    vol.commit()
    return res


@app.local_entrypoint()
def grid(b: int = 1000):
    res = grid_remote.remote(B=b)
    json.dump(res, open("out/e1e2/results_grid.json", "w"), indent=1)


@app.local_entrypoint()
def main(b: int = 1000):
    res, pngs = evaluate_remote.remote(B=b)
    os.makedirs("out/e1e2", exist_ok=True)
    json.dump(res, open("out/e1e2/results.json", "w"), indent=1)
    for k, v in pngs.items():
        open(f"docs/img/{k}.png", "wb").write(v)
        print(k, len(v) // 1024, "KB")
