"""Hand-coded placeholder trajectory for designing the renderer.

Not a model of anything: 16 damped springs kicked by band-wise onsets of a
real track, so the renderer can be designed against real musical timing
before the learned controller exists. Tension here is read off the annotated
drop times (non-causal); the learned body has to earn it.

    python scripts/placeholder_traj.py blokone_the_storm -o out/e3/placeholder
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

FPS = 50
N = 16
N_LIMB = 13


def smooth(x: np.ndarray, seconds: float) -> np.ndarray:
    """Causal one-pole low-pass with the given time constant."""
    a = 1.0 - np.exp(-1.0 / (seconds * FPS))
    y = np.empty_like(x, dtype=np.float64)
    acc = float(x[0])
    for i, v in enumerate(x):
        acc += a * (float(v) - acc)
        y[i] = acc
    return y


def robust_unit(x: np.ndarray, lo: float = 5, hi: float = 95) -> np.ndarray:
    a, b = np.percentile(x, [lo, hi])
    return np.clip((x - a) / max(b - a, 1e-9), 0.0, 1.0)


def tension_track(T: int, drops: list[float], ramp: float = 8.0) -> np.ndarray:
    t = np.arange(T) / FPS
    ten = np.zeros(T)
    for d in drops:
        x = np.clip((t - (d - ramp)) / ramp, 0.0, 1.0)
        build = np.where(t < d, x**1.8, 0.0)
        release = np.where(t >= d, np.exp(-np.clip(t - d, 0, 10) / 0.12), 0.0)
        ten = np.maximum(ten, np.maximum(build, release))
    return ten


def make(signals: Path, drops: list[float], seed: int = 0) -> dict[str, np.ndarray]:
    d = np.load(signals)
    rms = d["rms"].astype(np.float64)
    flux = d["flux"].astype(np.float64)
    mel = np.clip(d["logmel"].astype(np.float64), -60.0, None)
    T = len(rms)
    rng = np.random.default_rng(seed)

    # Six mel bands; onset strength = positive part of the band's rise.
    edges = np.linspace(0, mel.shape[1], 7).astype(int)
    bands = np.stack([mel[:, a:b].mean(1) for a, b in zip(edges[:-1], edges[1:])], 1)
    onsets = np.zeros_like(bands)
    for b in range(bands.shape[1]):
        e = smooth(bands[:, b], 0.03)
        rise = np.maximum(np.diff(e, prepend=e[0]), 0.0)
        onsets[:, b] = rise / max(np.percentile(rise, 98), 1e-9)
    onsets = np.clip(onsets, 0.0, 2.5)
    level = np.stack([robust_unit(smooth(bands[:, b], 3.0)) for b in range(6)], 1)

    loud = robust_unit(smooth(rms, 0.6))
    env = robust_unit(np.maximum.accumulate(rms) * 0 + smooth(rms, 0.06))
    cent = (mel - mel.min()) @ np.arange(mel.shape[1]) / np.maximum((mel - mel.min()).sum(1), 1e-9)
    hue = robust_unit(smooth(cent, 12.0))
    ten = tension_track(T, drops)

    drop_frames = {int(round(x * FPS)) for x in drops}
    freq = np.linspace(0.75, 2.6, N_LIMB)[rng.permutation(N_LIMB)]
    zeta = rng.uniform(0.07, 0.20, N_LIMB)
    band_of = np.arange(N_LIMB) % 6
    sign = rng.choice([-1.0, 1.0], N_LIMB)
    slow_sign = rng.choice([-1.0, 1.0], N_LIMB)
    contracted = rng.uniform(-0.5, 0.5, N_LIMB)
    drop_dir = rng.choice([-1.0, 1.0], N_LIMB)

    q = np.zeros((T, N))
    x = np.zeros(N_LIMB)
    v = np.zeros(N_LIMB)
    armed = np.ones(N_LIMB, bool)
    after = 0.0  # post-drop exuberance, decays over a few seconds
    effort = np.zeros(T)
    dt = 1.0 / FPS
    for t in range(T):
        tn = ten[t]
        if t in drop_frames:
            v += drop_dir * rng.uniform(9.0, 14.0, N_LIMB)
            after = 1.0
        after *= np.exp(-dt / 3.0)
        on = onsets[t, band_of]
        # Alternate the kick direction on every distinct onset in the band.
        hit = (on > 0.6) & armed
        sign = np.where(hit, -sign, sign)
        armed = np.where(hit, False, armed | (on < 0.25))
        w = 2 * np.pi * freq * (1.0 + 1.6 * tn)
        k = w**2
        c = 2 * (zeta + 0.25 * tn) * w
        rest = (1 - tn) * 0.45 * slow_sign * (level[t, band_of] - 0.5) * 2 + tn * contracted
        gain = (120.0 + 110.0 * after) * (0.35 + 0.65 * loud[t]) * (1.0 - 0.55 * tn)
        f = gain * on * sign * (w / (2 * np.pi * 1.5))
        a = -k * (x - rest) - c * v + f
        v = v + a * dt
        x = x + v * dt
        q[t, :N_LIMB] = x
        effort[t] = float(np.mean(f**2))
    q[:, :N_LIMB] = 1.5 * np.tanh(q[:, :N_LIMB] / 1.5)
    q[:, 13] = np.clip(2 * loud - 1 - 0.8 * ten, -1.5, 1.5)
    q[:, 14] = 2 * env - 1
    q[:, 15] = 2 * hue - 1
    effort = robust_unit(smooth(effort, 0.5), 0, 99)
    return {
        "q": q.astype(np.float32),
        "aux_tension": ten.astype(np.float32),
        "aux_effort": effort.astype(np.float32),
        "fps": np.array(FPS),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("name", help="track name under data/signals")
    ap.add_argument("-o", "--out-dir", default="out/e3/placeholder")
    ap.add_argument("--signals-dir", default="data/signals")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    sig = Path(args.signals_dir) / f"{args.name}.npz"
    drops = json.loads((Path(args.signals_dir) / f"{args.name}.drops.json").read_text())["drops_s"]
    out = make(sig, drops, args.seed)
    dst = Path(args.out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    np.savez(dst / f"{args.name}.npz", name=np.array(args.name), **out)
    q = out["q"]
    print(f"{dst / (args.name + '.npz')}: T={len(q)} std={q.std(0).round(2)}")


if __name__ == "__main__":
    main()
