"""Reading the packed 5 Hz features (written by cloud/train.py::pack)."""

import json

import numpy as np

from . import forecast as F


def load_tracks(PACK, need_h, splits=None, grid=False):
    """Per-track model inputs and targets, everything z-scored with the
    train statistics. Inputs come from forecast.inputs (availability shift)."""
    index = json.load(open(f"{PACK}/index.json"))
    st = np.load(f"{PACK}/stats.npz")
    ac, lm = np.load(f"{PACK}/ac.npy"), np.load(f"{PACK}/lm.npy")
    h = np.load(f"{PACK}/h.npy", mmap_mode="r") if need_h else None
    g = np.load(f"{PACK}/grid.npy") if grid else None
    meta = json.load(open(f"{PACK}/grid_meta.json")) if grid else {}
    out = []
    for t in index:
        if splits and t["split"] not in splits:
            continue
        s = slice(t["off"], t["off"] + t["n"])
        a = ac[s]
        dz = (np.concatenate([a[:, :64].reshape(-1, 8, 8).mean(2), a[:, 66:67]], 1) - st["d_mean"]) / st["d_std"]
        hz = None
        if need_h:
            hz = np.clip((np.asarray(h[s], np.float32) - st["h_mean"]) / st["h_std"], -8, 8).astype(np.float16)
        x = F.inputs((a - st["ac_mean"]) / st["ac_std"], (lm[s] - st["lm_mean"]) / st["lm_std"] if need_h else None, hz,
                     g[s] if grid else None)
        if grid:
            t = {**t, "grid": meta[t["name"]]}
        y, valid, drop = F.targets(dz, t["drops"])
        out.append({**t, "x": x, "y": y, "valid": valid, "drop": drop, "dz": dz.astype(np.float32)})
    return out
