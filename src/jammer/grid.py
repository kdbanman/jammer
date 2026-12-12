"""Metrical grid features for the Stage 5 oracle test.

The beat / downbeat grid comes from an offline tracker that hears the whole
track (NON-CAUSAL): these inputs are an oracle for "what if the model knew
musical time", not something a causal system has. Only the change events
used for "bars since the last large change" are causal."""

import numpy as np

from .labels import trailing
from .pooled import RATE

N_GRID = 19
PHRASES = (8, 16, 32)


def beat_numbers(beats):
    """Integer beat number of every detected beat on a steady grid, so that
    stretches without detected beats (breakdowns) do not lose count. The
    period is refined by regression because the tracker quantises to 20 ms."""
    ibi = np.diff(beats)
    period = float(np.median(ibi))
    for _ in range(4):
        n = np.r_[0.0, np.cumsum(np.maximum(np.round(ibi / period), 1))]
        period = float(np.polyfit(n, beats, 1)[0])
    return n, period


def analyse(beats, downbeats, duration):
    """Grid quality. `clean` = steady tempo (>= 90 % of beat intervals within
    10 % of a whole number of periods), one downbeat phase (>= 90 % of
    downbeats on the same beat number modulo 4) and beats spanning >= 80 %
    of the track. Also tempo (bpm) and `first`, the downbeat phase."""
    out = {"clean": False, "tempo": 0.0, "stable": 0.0, "phase_agree": 0.0, "coverage": 0.0}
    if len(beats) < 100 or len(downbeats) < 20:
        return out
    n, period = beat_numbers(beats)
    ibi = np.diff(beats)
    idx = np.abs(beats[None, :] - downbeats[:, None]).argmin(1)
    counts = np.bincount(n[idx].astype(int) % 4, minlength=4)
    out.update(tempo=60.0 / period, stable=float((np.abs(ibi - np.diff(n) * period) <= 0.1 * period).mean()),
               phase_agree=float(counts.max() / counts.sum()), coverage=float((beats[-1] - beats[0]) / duration),
               first=int(counts.argmax()))
    out["clean"] = bool(out["stable"] >= 0.9 and out["phase_agree"] >= 0.9 and out["coverage"] >= 0.8)
    return out


def bar_position(beats, first, t):
    """Continuous bar position at times t (0 at the first downbeat-phase
    beat), interpolating between beats and extrapolating at the fitted tempo."""
    n, period = beat_numbers(beats)
    pos = np.interp(t, beats, n)
    pos = np.where(t < beats[0], (t - beats[0]) / period, pos)
    pos = np.where(t > beats[-1], n[-1] + (t - beats[-1]) / period, pos)
    return (pos - first) / 4.0


def change_events(lowband, jump=8.0):
    """Causal large-change events from the 5 Hz low-band level: the 2 s mean
    differs by >= `jump` dB from the mean of the 8 s before it. Returns
    (detect_step, anchor_step): detected with features <= detect_step, the
    change itself placed 2 s earlier."""
    r = int(RATE)
    now = trailing(lowband.astype(np.float64), 2 * r)
    before = np.r_[np.full(2 * r, np.nan), trailing(lowband.astype(np.float64), 8 * r)[: -2 * r]]
    hit = np.abs(now - before) >= jump
    out, last = [], -10**9
    for s in np.flatnonzero(hit & ~np.r_[False, hit[:-1]]):
        if s - last >= 4 * r:
            out.append((int(s), int(s) - 2 * r))
            last = s
    return out


def features(beats, downbeats, lowband):
    """[T, N_GRID] float32 for a 5 Hz track, row t = forecast step t (time
    (t + 1) / 5 s), and the analysis dict. All zeros if the grid is not clean."""
    T = len(lowband)
    info = analyse(beats, downbeats, T / RATE)
    f = np.zeros((T, N_GRID), np.float32)
    if not info["clean"]:
        return f, info
    now = (np.arange(T) + 1) / RATE
    bar = bar_position(beats, info["first"], now)
    anchor = np.full(T, bar_position(beats, info["first"], np.zeros(1))[0])
    for s, a in change_events(lowband):
        if s + 1 < T:  # usable from the step after it was detected
            anchor[s + 1 :] = bar_position(beats, info["first"], np.array([(a + 1) / RATE]))[0]
    since = bar - anchor
    cols = [np.full(T, info["tempo"] / 100.0 - 1.3)]
    for ph in [bar * 4.0, bar] + [bar / n for n in PHRASES] + [since / n for n in PHRASES]:
        cols += [np.sin(2 * np.pi * ph), np.cos(2 * np.pi * ph)]
    cols += [np.minimum(since, 64.0) / 64.0, np.ones(T)]
    return np.stack(cols, 1).astype(np.float32), info


def drop_phases(beats, first, drops):
    """Bar positions of drop onsets (relative to the first downbeat)."""
    return bar_position(beats, first, np.asarray(drops, np.float64)) if len(drops) else np.zeros(0)
