"""E3 data layer: tracks as dicts of aligned feature arrays, and the window
sampler used by the trainer.

A prepared track is

    name    str
    fast    [T50, F]  float32, standardised; the first N_DESC columns are the
                      "descriptor" the music targets are made of
    slow    [T5, S]   float32, standardised; row j summarises audio up to the
                      end of 5 Hz step j (frames < 10 (j + 1))
    music   [T10, N_DESC]  descriptor mean-pooled to 10 Hz (target views
                      `music_now` / `music_next` slice this)
    summ    [G, 18]   standardised summary (mean and std over time) of the
                      "now" descriptor of the window starting at each point
                      of a 1 s grid (frame BURN_MAX + 50 g)
    level   [T50]     causal musical level in [-2, 2] (see `causal_level`);
                      used only to price effort in the loss, never an input
    nbr     [G, NBR_K] present-matched neighbours: grid indices of the
                      windows of the same track whose summary is nearest,
                      at least 12 s from the anchor and from each other
                      (-1 where none is left)
    labels  dict of arrays (analysis only, never an input)
    drops   list of drop times in s (non-causal, analysis only; may be empty)

with T50 a multiple of 10, T5 = T50 / 10, T10 = T50 / 5.

Two sources: the local E0 signal files (`load_e0_track`) and the corpus
export (`load_export_track`). `prepare` turns raw tracks from either into
prepared ones using statistics of the training tracks only.
"""

import json
import os

import numpy as np
import torch

from .body import FAST_LAG

FPS = 50
SLOW_EVERY = 10  # 50 Hz frames per slow step
MUSIC_EVERY = 5  # 50 Hz frames per music-target frame (10 Hz)
N_DESC = 9
OBS = 4 * FPS  # observed motion window
NEXT = 8 * FPS  # "next" target span, right after the observed window
MIN_GAP = OBS + NEXT  # 12 s: same-track windows this far apart share no target audio
BURN_MAX = 6 * FPS  # longest burn-in the sampler leaves room for
SLOW_WINDOWS_S = (4, 16, 64)
GRID = 5 * SLOW_EVERY  # frames between points of the present-matching grid (1 s)
NBR_K = 8
LEVEL_COLS = (N_DESC, N_DESC + 1)  # loudness (rms) and low-band energy, in both formats
SYNC_MARGIN = 30  # frames (0.6 s) of fast features either side of the window for the sync head
SYNC_CTX = 4  # extra past frames for its causal 5-frame convolution


# -- loaders (raw, unstandardised) -------------------------------------------
def load_e0_track(path):
    """Local E0 signals. fast = 8 coarse log-mel bands, flux | rms, low band,
    total LM surprise (12 columns; descriptor = the first 9). No slow
    features: `prepare` builds the long-window stand-in."""
    d = np.load(path)
    T = len(d["rms"]) // SLOW_EVERY * SLOW_EVERY
    mel = np.maximum(d["logmel"][:T], -60.0).reshape(T, 8, 8).mean(2)
    fast = np.column_stack(
        [
            mel,
            np.log1p(d["flux"][:T]),
            20 * np.log10(d["rms"][:T] + 1e-3),
            np.maximum(d["lowband"][:T], -30.0),
            d["nll"][:T].sum(1),
        ]
    ).astype(np.float32)
    name = os.path.splitext(os.path.basename(path))[0]
    drops = []
    dj = os.path.splitext(path)[0] + ".drops.json"
    if os.path.exists(dj):
        drops = json.load(open(dj))["drops_s"]
    return dict(name=name, fast=fast, slow=None, labels={}, drops=drops)


# Key names of the corpus export. ASSUMED until the export exists: adjust
# here (and only here) when the real files arrive.
EXPORT_KEYS = dict(fast="fast", fc_mean="forecast_mean", fc_logvar="forecast_logvar", drop="drop_prob", hidden="hidden")


def load_export_track(path):
    """STUB for the corpus export format -- written against the agreed shapes,
    not yet run on a real file.

    Per-track npz with
      fast[T50,14]           9-dim descriptor, rms, lowband, centroid, nll, entropy
      forecast means/logvars [T5,6,9]   (6 future windows x 9 descriptor dims)
      drop probabilities     [T5,6]
      hidden                 [T5,256]
      label_*                arrays, kept as `labels` for analysis only
    Row j of every 5 Hz array is assumed to be computed from audio up to the
    end of 5 Hz step j; if the export stamps rows differently, shift here.
    slow = [means, logvars, drop probs, hidden] flattened: 54+54+6+256 = 370.
    """
    d = np.load(path)
    K = EXPORT_KEYS
    fast = d[K["fast"]].astype(np.float32)
    n5 = min(len(fast) // SLOW_EVERY, len(d[K["hidden"]]))
    slow = np.concatenate(
        [
            d[K["fc_mean"]][:n5].reshape(n5, -1),
            d[K["fc_logvar"]][:n5].reshape(n5, -1),
            d[K["drop"]][:n5].reshape(n5, -1),
            d[K["hidden"]][:n5].reshape(n5, -1),
        ],
        axis=1,
    ).astype(np.float32)
    labels = {k[len("label_") :]: d[k] for k in d.files if k.startswith("label_")}
    name = os.path.splitext(os.path.basename(path))[0]
    return dict(name=name, fast=fast[: n5 * SLOW_EVERY], slow=slow, labels=labels, drops=[])


def load_track(path):
    """Dispatch on the file's keys."""
    with np.load(path) as d:
        e0 = "logmel" in d.files
    return load_e0_track(path) if e0 else load_export_track(path)


# -- slow stand-in -------------------------------------------------------------
def slow_standin(fast):
    """Causal long-window statistics of the (standardised) fast features at
    5 Hz: for each of the past 4, 16, 64 s, the mean and a slope (mean of the
    recent half minus mean of the older half). Row j uses frames
    < 10 (j + 1) only. -> [T5, 6 F]."""
    T, F = fast.shape
    b = fast.reshape(T // SLOW_EVERY, SLOW_EVERY, F).mean(1).astype(np.float64)
    c = np.concatenate([np.zeros((1, F)), np.cumsum(b, 0)])
    end = np.arange(len(b)) + 1  # exclusive end of the window, in 5 Hz steps

    def mean(lo, hi):  # mean of b[lo:hi], 0 where empty
        n = (hi - lo)[:, None]
        return np.where(n > 0, (c[hi] - c[lo]) / np.maximum(n, 1), 0.0)

    cols = []
    for sec in SLOW_WINDOWS_S:
        w = sec * FPS // SLOW_EVERY
        lo, mid = np.maximum(end - w, 0), np.maximum(end - w // 2, 0)
        older = mean(lo, mid)
        cols += [mean(lo, end), np.where((mid - lo)[:, None] > 0, mean(mid, end) - older, 0.0)]
    return np.concatenate(cols, 1).astype(np.float32)


# -- standardisation -----------------------------------------------------------
def _stats(arrays):
    x = np.concatenate(arrays, 0).astype(np.float64)
    return x.mean(0).astype(np.float32), (x.std(0) + 1e-6).astype(np.float32)


def prepare(raw_tracks, stats=None):
    """Standardise raw tracks and add slow stand-in / music targets.
    stats=None fits the statistics on these tracks (pass training tracks);
    otherwise the given statistics are applied. Returns (tracks, stats)."""
    fit = stats is None
    stats = {} if fit else stats
    if fit:
        stats["fast_mean"], stats["fast_std"] = _stats([t["fast"] for t in raw_tracks])
    out = []
    for t in raw_tracks:
        T = len(t["fast"]) // SLOW_EVERY * SLOW_EVERY
        fast = ((t["fast"][:T] - stats["fast_mean"]) / stats["fast_std"]).astype(np.float32)
        slow = slow_standin(fast) if t["slow"] is None else t["slow"][: T // SLOW_EVERY]
        out.append({**t, "fast": fast, "slow": slow})
    if fit:
        stats["slow_mean"], stats["slow_std"] = _stats([t["slow"] for t in out])
    for t in out:
        t["slow"] = ((t["slow"] - stats["slow_mean"]) / stats["slow_std"]).astype(np.float32)
        T = len(t["fast"])
        t["music"] = t["fast"][:, :N_DESC].reshape(T // MUSIC_EVERY, MUSIC_EVERY, N_DESC).mean(1)
        t["summ"] = now_summary(t)
        t["level"] = causal_level(t["fast"])
    if fit:
        stats["summ_mean"], stats["summ_std"] = _stats([t["summ"] for t in out])
    for t in out:
        t["summ"] = ((t["summ"] - stats["summ_mean"]) / stats["summ_std"]).astype(np.float32)
        t["nbr"] = neighbour_table(t["summ"])
    return out, stats


def causal_level(fast, smooth_s=1.0, prior_s=10.0, prior_var=3.0):
    """Musical level per frame: loudness + low band (standardised columns),
    1 s trailing mean, z-scored against the mean / std of the track so far
    (with a 10 s prior of mean 0 so the first seconds are defined), clipped
    to [-2, 2]. Causal: frame t uses frames <= t."""
    x = fast[:, LEVEL_COLS[0]].astype(np.float64) + fast[:, LEVEL_COLS[1]]
    n = int(smooth_s * FPS)
    c = np.concatenate([[0.0], np.cumsum(x)])
    i = np.arange(len(x)) + 1
    xs = (c[i] - c[np.maximum(i - n, 0)]) / np.minimum(i, n)
    n0 = prior_s * FPS
    mu = np.cumsum(xs) / (i + n0)
    var = (np.cumsum(xs * xs) + n0 * prior_var) / (i + n0) - mu**2
    return np.clip((xs - mu) / np.sqrt(np.maximum(var, 1e-3)), -2, 2).astype(np.float32)


# -- present matching -----------------------------------------------------------
def n_grid(track):
    return (n_starts(track) - 1) // (GRID // SLOW_EVERY) + 1 if n_starts(track) > 0 else 0


def grid_frame(g):
    """Start frame of the observed window at grid index g."""
    return BURN_MAX + GRID * g


def now_summary(track):
    """Unstandardised [G, 2 N_DESC]: per-dimension mean and std over time of
    the "now" descriptor (4 s) of every grid window."""
    G, n = n_grid(track), OBS // MUSIC_EVERY
    if G == 0:
        return np.zeros((0, 2 * N_DESC), np.float32)
    m = track["music"].astype(np.float64)
    a = (grid_frame(np.arange(G))) // MUSIC_EVERY
    c1 = np.concatenate([np.zeros((1, N_DESC)), np.cumsum(m, 0)])
    c2 = np.concatenate([np.zeros((1, N_DESC)), np.cumsum(m * m, 0)])
    mean = (c1[a + n] - c1[a]) / n
    var = np.maximum((c2[a + n] - c2[a]) / n - mean**2, 0)
    return np.concatenate([mean, np.sqrt(var)], 1).astype(np.float32)


def neighbour_table(summ, k=NBR_K):
    """For every grid window, the k nearest windows by summary distance,
    chosen greedily so that they are >= 12 s from the anchor and from each
    other (so their targets share no audio). -> int [G, k], -1 = none."""
    G = len(summ)
    nbr = np.full((G, k), -1, np.int64)
    if G == 0:
        return nbr
    gap = MIN_GAP // GRID
    x = summ.astype(np.float64)
    d = (x * x).sum(1)[:, None] + (x * x).sum(1)[None] - 2 * x @ x.T
    idx = np.arange(G)
    d[np.abs(idx[:, None] - idx[None]) < gap] = np.inf
    for j in range(k):
        best = d.argmin(1)
        ok = np.isfinite(d[idx, best])
        nbr[ok, j] = best[ok]
        d[np.abs(idx[None] - best[:, None]) < gap] = np.inf  # too close to the one just taken
    return nbr


# -- target views ---------------------------------------------------------------
def music_now(track, t0):
    """Descriptor over the observed window [t0, t0 + 4 s) at 10 Hz -> [40, 9]."""
    return track["music"][t0 // MUSIC_EVERY : (t0 + OBS) // MUSIC_EVERY]


def music_next(track, t0, delta=True):
    """Descriptor over the following 8 s [t0 + 4 s, t0 + 12 s) -> [80, 9].
    delta=True (the default target): minus the mean descriptor of the
    observed 4 s, i.e. how the music is about to change rather than what it
    will be (which, music being autocorrelated, the present largely gives)."""
    nxt = track["music"][(t0 + OBS) // MUSIC_EVERY : (t0 + OBS + NEXT) // MUSIC_EVERY]
    return nxt - music_now(track, t0).mean(0) if delta else nxt


def n_starts(track):
    """Number of valid observed-window starts on the 0.2 s grid. Start index
    i is frame BURN_MAX + 10 i; the window needs BURN_MAX frames before it
    and the 8 s target after it."""
    return max((len(track["fast"]) - BURN_MAX - OBS - NEXT) // SLOW_EVERY + 1, 0)


def window(track, t0, burn):
    """Controller inputs for a sequence of `burn` frames of burn-in followed
    by the observed window starting at frame t0 (both multiples of 10)."""
    a = t0 - burn
    return track["fast"][a : t0 + OBS], track["slow"][a // SLOW_EVERY : (t0 + OBS) // SLOW_EVERY]


def collate(tracks, picks, burn, slow_picks=None, delta=True):
    """picks: list of (track index, t0). slow_picks: where to take the slow
    features from instead (the shuffled-slow control)."""
    slow_picks = slow_picks or picks
    f = lambda xs: torch.from_numpy(np.stack(xs))
    return dict(
        fast=f([window(tracks[i], t0, burn)[0] for i, t0 in picks]),
        slow=f([window(tracks[i], t0, burn)[1] for i, t0 in slow_picks]),
        now=f([music_now(tracks[i], t0) for i, t0 in picks]),
        next=f([music_next(tracks[i], t0, delta) for i, t0 in picks]),
        level=f([tracks[i]["level"][t0 - burn : t0 + OBS] for i, t0 in picks]),
        # fast features for the sync head: row k is frame t0 - FAST_LAG - SYNC_MARGIN - SYNC_CTX + k
        sync=f([tracks[i]["fast"][t0 - FAST_LAG - SYNC_MARGIN - SYNC_CTX : t0 + OBS - FAST_LAG + SYNC_MARGIN] for i, t0 in picks]),
        track=torch.tensor([i for i, _ in picks]),
        t0=torch.tensor([t0 for _, t0 in picks]),
        burn=burn,
    )


def _spaced(n, k, gap, rng):
    """k start indices in [0, n) pairwise at least `gap` apart."""
    free = n - 1 - (k - 1) * gap
    x = np.sort(rng.integers(0, free + 1, size=k))
    return x + gap * np.arange(k)


def sample_picks(tracks, batch, rng):
    """Half of the batch from one track at times >= 12 s apart (fewer if the
    track is too short), the rest from other tracks (also >= 12 s apart
    within a track)."""
    gap = MIN_GAP // SLOW_EVERY
    ns = np.array([n_starts(t) for t in tracks])
    cap = np.where(ns > 0, (ns - 1) // gap + 1, 0)  # windows that fit per track
    ok = np.flatnonzero(cap > 0)
    focus = rng.choice(ok)
    counts = np.zeros(len(tracks), int)
    counts[focus] = min(batch // 2, cap[focus])
    others = ok[ok != focus] if len(ok) > 1 else ok
    while counts.sum() < batch:
        room = others[counts[others] < cap[others]]
        if len(room) == 0:
            break
        counts[rng.choice(room)] += 1
    picks = []
    for i in np.flatnonzero(counts):
        for s in _spaced(ns[i], counts[i], gap, rng):
            picks.append((int(i), int(BURN_MAX + SLOW_EVERY * s)))
    return picks


def sample_matched(tracks, n, group, rng):
    """About n picks in groups of `group`: a random anchor window and its
    nearest present-matched neighbours (same track first; if the track runs
    out, the nearest window of a few other tracks)."""
    Gs = np.array([len(t["nbr"]) for t in tracks])
    ok = np.flatnonzero(Gs > 0)
    picks = []
    while len(picks) + group <= n:
        i = int(rng.choice(ok))
        a = int(rng.integers(Gs[i]))
        members = [(i, a)] + [(i, int(j)) for j in tracks[i]["nbr"][a] if j >= 0][: group - 1]
        others = [j for j in ok if j != i]
        for j in rng.permutation(others)[: 2 * (group - len(members))]:
            if len(members) == group:
                break
            d = ((tracks[j]["summ"] - tracks[i]["summ"][a]) ** 2).sum(1)
            members.append((int(j), int(d.argmin())))
        picks += [(i, int(grid_frame(g))) for i, g in members]
    return picks


def near_mask(track, t0):
    """[B, B] bool: pairs of different windows of the same track closer than
    12 s. Their audio overlaps, so they are not used as negatives."""
    same = track[:, None] == track[None, :]
    near = (t0[:, None] - t0[None, :]).abs() < MIN_GAP
    return same & near & ~torch.eye(len(track), dtype=torch.bool)


def sample_batch(tracks, batch, burn, rng, shuffle_slow=False, delta=True, match_frac=0.5, match_group=4):
    """match_frac of the batch is present-matched groups (see
    sample_matched); the rest is half one track, half other tracks."""
    picks = sample_matched(tracks, int(round(match_frac * batch)), match_group, rng) if match_frac > 0 else []
    picks += sample_picks(tracks, batch - len(picks), rng)
    slow_picks = None
    if shuffle_slow:  # slow features from an unrelated track / time
        ns = np.array([n_starts(t) for t in tracks])
        ok = np.flatnonzero(ns > 0)
        slow_picks = [(int(i), int(BURN_MAX + SLOW_EVERY * rng.integers(ns[i]))) for i in rng.choice(ok, len(picks))]
    return collate(tracks, picks, burn, slow_picks, delta)
