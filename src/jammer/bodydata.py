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
export (`load_export_track` / `load_export_corpus`). `prepare` turns raw
tracks from either into prepared ones using statistics of the training
tracks only.

Export tracks are "lazy": `fast` and `slow` stay raw float16 memory maps and
are standardised window by window, so 2,000 tracks cost a few hundred MB per
process (the maps are shared between processes). Always read features
through `fast_of` / `slow_of`.

`fast_lags` (per column, frames) says how late each fast column may be used:
6 everywhere for the E0 files; for the export 1 for the acoustic columns
(row f uses audio up to the end of frame f, so it is usable at frame f + 1)
and 6 for LM surprise and entropy.
"""

import json
import os

import numpy as np
import torch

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
FLUX_COL = N_DESC - 1  # onset strength, in both formats
E0_LAGS = [6] * 12
EXPORT_LAGS = [1] * 12 + [6, 6]  # acoustic columns | nll, entropy
# floors for the raw export columns rms_db and lowband_db (digital silence is -95 / -50)
EXPORT_FLOOR = np.array([-np.inf] * 9 + [-60.0, 0.0] + [-np.inf] * 3, np.float32)
SLOW_VARIANTS = {
    "long": ("long_mu", "long_logvar", "long_pdrop", "long_hidden"),  # 54 + 54 + 6 + 256 = 370
    "short": ("short_mu", "short_logvar", "short_pdrop"),  # 114
}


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
    return dict(name=name, fast=fast, slow=None, labels={}, drops=drops, fast_lags=E0_LAGS)


def _export_slow(d, variant):
    n = len(d["d"])
    return np.concatenate([d[k].reshape(n, -1) for k in SLOW_VARIANTS[variant]], 1).astype(np.float16)


def load_export_track(path, slow="long"):
    """One track of the corpus export (data/export/README.md): `path` is
    tracks/<name>.npz, with its 50 Hz features in fast/<name>.npy.

    Timing. 5 Hz row t was computed from audio before t * 0.2 s and may be
    shown from (t + 1) * 0.2 s, i.e. from frame 10 (t + 1). That is exactly
    when the controller first uses slow[t] (one 5 Hz step late), so
    slow[j] = export row j with no further shift. Fast row f covers audio
    [f/50, (f+1)/50) s and is not shifted; `EXPORT_LAGS` delays the acoustic
    columns by 1 frame and nll / entropy by 6.

    slow: "long" (long_mu, long_logvar, long_pdrop, long_hidden: 370
    columns), "short" (short_mu, short_logvar, short_pdrop: 114) or "none"
    (a single zero column; the reactive body does not read it).
    Returns a raw lazy track; arrays are float16 (fast memory-mapped)."""
    d = np.load(path)
    fast = np.load(path.replace(os.sep + "tracks" + os.sep, os.sep + "fast" + os.sep)[:-4] + ".npy", mmap_mode="r")
    n5 = min(len(d["d"]), len(fast) // SLOW_EVERY)
    s = np.zeros((n5, 1), np.float16) if slow == "none" else _export_slow(d, slow)[:n5]
    labels = {k[len("label_") :]: d[k] for k in d.files if k.startswith("label_")}
    return dict(
        name=os.path.basename(path)[:-4],
        fast=fast[: n5 * SLOW_EVERY],
        slow=s,
        labels=labels,
        drops=[float(x) for x in d["label_drops"]],
        fast_lags=EXPORT_LAGS,
        fast_floor=EXPORT_FLOOR,
        lazy=True,
    )


def export_index(root):
    return json.load(open(os.path.join(root, "index.json")))["tracks"]


def _slow_cache(root, variant):
    """All tracks' slow features of one variant in a single float16 memory
    map (built on first use under <root>/cache/): -> array, {name: (a, b)}."""
    base = os.path.join(root, "cache", f"slow_{variant}")
    if not os.path.exists(base + ".json"):
        os.makedirs(os.path.dirname(base), exist_ok=True)
        index = export_index(root)
        width = sum({"mu": 54, "logvar": 54, "pdrop": 6, "hidden": 256}[k.split("_")[1]] for k in SLOW_VARIANTS[variant])
        out = np.lib.format.open_memmap(base + ".tmp.npy", "w+", np.float16, (sum(t["steps"] for t in index), width))
        offsets, a = {}, 0
        for t in index:
            x = _export_slow(np.load(os.path.join(root, "tracks", t["name"] + ".npz")), variant)
            out[a : a + len(x)] = x
            offsets[t["name"]] = (a, a + len(x))
            a += len(x)
        out.flush()
        del out
        os.replace(base + ".tmp.npy", base + ".npy")
        json.dump(offsets, open(base + ".json", "w"))
    return np.load(base + ".npy", mmap_mode="r"), json.load(open(base + ".json"))


def load_export_corpus(root, slow="long", split="train", names=None, limit=None, seed=0):
    """Raw lazy tracks of one split of the export (or the named tracks; a
    name may omit the "case/" prefix). limit: a fixed random subset."""
    index = export_index(root)
    if names is not None:
        by = {t["name"].split("/")[-1]: t for t in index}
        index = [by[n.split("/")[-1]] for n in names]
    else:
        index = [t for t in index if t["split"] == split]
        if limit and limit < len(index):
            keep = np.sort(np.random.default_rng(seed).choice(len(index), limit, replace=False))
            index = [index[i] for i in keep]
    cache, offsets = _slow_cache(root, slow) if slow != "none" else (None, None)
    out = []
    for t in index:
        fast = np.load(os.path.join(root, "fast", t["name"] + ".npy"), mmap_mode="r")
        n5 = min(t["steps"], len(fast) // SLOW_EVERY)
        a = offsets[t["name"]][0] if cache is not None else 0
        s = cache[a : a + n5] if cache is not None else np.zeros((n5, 1), np.float16)
        d = np.load(os.path.join(root, "tracks", t["name"] + ".npz"))
        out.append(
            dict(
                name=t["name"].split("/")[-1],
                key=t["name"],
                fast=fast[: n5 * SLOW_EVERY],
                slow=s,
                labels={},
                drops=[float(x) for x in d["label_drops"]],
                fast_lags=EXPORT_LAGS,
                fast_floor=EXPORT_FLOOR,
                lazy=True,
                info={k: t[k] for k in ("artist", "title", "licence", "duration", "split")},
            )
        )
    return out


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
    """Per-column mean and std over the rows of all arrays (an iterable;
    accumulated one array at a time)."""
    n, s1, s2 = 0, 0.0, 0.0
    for x in arrays:
        x = np.asarray(x, np.float64)
        n, s1, s2 = n + len(x), s1 + x.sum(0), s2 + (x * x).sum(0)
    mean = s1 / n
    return mean.astype(np.float32), (np.sqrt(np.maximum(s2 / n - mean**2, 0)) + 1e-6).astype(np.float32)


def _raw_fast(t, a=None, b=None):
    x = np.asarray(t["fast"][a:b], np.float32)
    return np.maximum(x, t["fast_floor"]) if "fast_floor" in t else x


def fast_of(track, a=None, b=None):
    """Standardised float32 fast features, frames [a, b), of a prepared track."""
    if "norm" not in track:
        return track["fast"][a:b]
    return (_raw_fast(track, a, b) - track["norm"]["fast_mean"]) / track["norm"]["fast_std"]


def slow_of(track, a=None, b=None):
    """Standardised float32 slow features, 5 Hz rows [a, b)."""
    if "norm" not in track:
        return track["slow"][a:b]
    return (np.asarray(track["slow"][a:b], np.float32) - track["norm"]["slow_mean"]) / track["norm"]["slow_std"]


def prepare(raw_tracks, stats=None, fit_sample=300):
    """Standardise raw tracks and add slow stand-in, music targets, level and
    the present-matching tables. stats=None fits the statistics on these
    tracks (pass training tracks; at most `fit_sample` of them, a fixed
    random subset, are read for it); otherwise the given statistics are
    applied. Lazy tracks keep raw arrays and standardise on access.
    Returns (tracks, stats)."""
    fit = stats is None
    stats = {} if fit else stats
    sample = np.arange(len(raw_tracks))
    if fit and len(sample) > fit_sample:
        sample = np.sort(np.random.default_rng(0).choice(len(sample), fit_sample, replace=False))
    if fit:
        stats["fast_mean"], stats["fast_std"] = _stats(_raw_fast(raw_tracks[i]) for i in sample)
    out = []
    for t in raw_tracks:
        T = len(t["fast"]) // SLOW_EVERY * SLOW_EVERY
        fast = ((_raw_fast(t, 0, T) - stats["fast_mean"]) / stats["fast_std"]).astype(np.float32)
        t = {**t, "slow": slow_standin(fast) if t["slow"] is None else t["slow"][: T // SLOW_EVERY]}
        t["music"] = fast[:, :N_DESC].reshape(T // MUSIC_EVERY, MUSIC_EVERY, N_DESC).mean(1)
        t["level"] = causal_level(fast)
        t["fast"] = t["fast"][:T] if t.get("lazy") else fast
        t["summ"] = now_summary(t)
        out.append(t)
    if fit:
        stats["slow_mean"], stats["slow_std"] = _stats(out[i]["slow"] for i in sample)
        stats["summ_mean"], stats["summ_std"] = _stats(out[i]["summ"] for i in sample)
    for t in out:
        if t.get("lazy"):
            t["norm"] = stats
        else:
            t["slow"] = ((t["slow"] - stats["slow_mean"]) / stats["slow_std"]).astype(np.float32)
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
    """Controller inputs for a sequence of `burn` frames of lead-in followed
    by the observed window starting at frame t0 (both multiples of 10). If
    the lead-in reaches before the track's start it is zero-padded there."""
    a = max(t0 - burn, 0)
    fast, slow = fast_of(track, a, t0 + OBS), slow_of(track, a // SLOW_EVERY, (t0 + OBS) // SLOW_EVERY)
    pad = burn - (t0 - a)
    if pad:
        fast = np.concatenate([np.zeros((pad, fast.shape[1]), np.float32), fast])
        slow = np.concatenate([np.zeros((pad // SLOW_EVERY, slow.shape[1]), np.float32), slow])
    return fast, slow


def collate(tracks, picks, burn, slow_picks=None, delta=True, warm=0):
    """picks: list of (track index, t0). slow_picks: where to take the slow
    features from instead (the shuffled-slow control). warm: extra frames of
    warm-up before the burn-in (fast / slow then span warm + burn + 4 s);
    `start` is the frame of each sequence at which its track begins (0
    unless the warm-up reaches before the track's start)."""
    slow_picks = slow_picks or picks
    f = lambda xs: torch.from_numpy(np.stack(xs))
    return dict(
        fast=f([window(tracks[i], t0, burn + warm)[0] for i, t0 in picks]),
        slow=f([window(tracks[i], t0, burn + warm)[1] for i, t0 in slow_picks]),
        start=torch.tensor([max(burn + warm - t0, 0) for _, t0 in picks]),
        warm=warm,
        now=f([music_now(tracks[i], t0) for i, t0 in picks]),
        next=f([music_next(tracks[i], t0, delta) for i, t0 in picks]),
        level=f([tracks[i]["level"][t0 - burn : t0 + OBS] for i, t0 in picks]),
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


def sample_batch(tracks, batch, burn, rng, shuffle_slow=False, delta=True, match_frac=0.5, match_group=4, warm=0):
    """match_frac of the batch is present-matched groups (see
    sample_matched); the rest is half one track, half other tracks."""
    picks = sample_matched(tracks, int(round(match_frac * batch)), match_group, rng) if match_frac > 0 else []
    picks += sample_picks(tracks, batch - len(picks), rng)
    slow_picks = None
    if shuffle_slow:  # slow features from an unrelated track / time
        ns = np.array([n_starts(t) for t in tracks])
        ok = np.flatnonzero(ns > 0)
        slow_picks = [(int(i), int(BURN_MAX + SLOW_EVERY * rng.integers(ns[i]))) for i in rng.choice(ok, len(picks))]
    return collate(tracks, picks, burn, slow_picks, delta, warm)
