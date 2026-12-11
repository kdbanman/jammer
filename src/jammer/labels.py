"""Analysis labels: drop onsets and repeated sections (NON-CAUSAL, never
model inputs) and a causal acoustic build detector (used only to condition
the evaluation)."""

import numpy as np

from .analysis import before_after, smooth
from .pooled import RATE


def detect_drops(lowband_db, fr=50.0, span=4.0, long=8.0, min_jump=8.0, low_db=8.0, full_db=4.0,
                 low_frac=0.6, full_frac=0.6, min_gap=8.0):
    """Drop onset times (s) from the 50 Hz low-band level. NON-CAUSAL.

    Like analysis.detect_drops (a jump of the `span`-second mean level), but
    the jump may be smaller (`min_jump`, soft entries) and must separate two
    sustained states: for >= `low_frac` of the `long` seconds before, the 1 s
    level is >= `low_db` under the track's full level (so a one-bar fill
    does not count as a breakdown), and for >= `full_frac` of the `long`
    seconds after it is within `full_db` of it. Full level = 75th percentile
    of the 1 s level."""
    x = np.maximum(lowband_db, np.percentile(lowband_db, 90) - 40).astype(np.float64)
    n1 = int(fr)
    s1 = np.r_[smooth(x, 1.0, fr)[n1 // 2 :], np.full(n1 // 2, x[-n1:].mean())]  # centred 1 s level
    full = np.percentile(s1, 75)
    before, after = before_after(x, span, fr)
    jump = after - before
    low_before, _ = before_after((s1 < full - low_db).astype(np.float64), long, fr)
    _, full_after = before_after((s1 > full - full_db).astype(np.float64), long, fr)
    n = int(span * fr)
    ok = (jump >= min_jump) & (low_before >= low_frac) & (full_after >= full_frac)
    ok[:n] = False
    ok[len(x) - n :] = False
    fast = smooth(x, 0.1, fr)
    rise = np.r_[np.zeros(5), fast[5:] - fast[:-5]]
    drops = []
    for i in np.argsort(-np.where(ok, jump, -np.inf)):
        if not ok[i]:
            break
        if all(abs(i - d) >= min_gap * fr for d in drops):
            drops.append(i)
    w = int(fr)
    refined = sorted(max(i - w, 0) + int(np.argmax(rise[max(i - w, 0) : i + w])) - 4 for i in drops)
    return [float(round(i / fr, 2)) for i in refined]


def trailing(x, n):
    """Mean of x over the trailing n rows (fewer at the start)."""
    c = np.concatenate([[0.0], np.cumsum(x, dtype=np.float64)])
    i = np.arange(len(x)) + 1
    j = np.maximum(i - n, 0)
    return (c[i] - c[j]) / (i - j)


def trailing_max(x, n):
    out = x.copy()
    for k in range(1, n):
        out[k:] = np.maximum(out[k:], x[:-k])
    return out


def detect_builds(tr, out_db=8.0, memory=60.0, rise_db=2.0):
    """Causal build detector on a 5 Hz track dict: build[s] uses steps <= s.

    Fires while (a) the bass is out: every step of the last second has a
    low-band level >= `out_db` under the highest 4 s level of the past
    `memory` seconds (so it stops within a step of the bass returning), and (b)
    something is rising: the upper bands (top three of eight coarse mel
    bands) are >= `rise_db` louder over the last 2 s than 6-8 s ago, or
    spectral flux is >= 25 % above its level 6-8 s ago. Callers shift the
    mask by one step before using it at forecast time."""
    r = int(RATE)
    low = tr["lowband"].astype(np.float64)
    ref = trailing_max(trailing(low, 4 * r), int(memory * r))
    bass_out = trailing_max(low, r) <= ref - out_db
    hi = tr["logmel"][:, 40:].mean(1).astype(np.float64)
    hi2, fl2 = trailing(hi, 2 * r), trailing(tr["flux"].astype(np.float64), 2 * r)
    lag = 6 * r
    hi_then = np.r_[np.full(lag, np.inf), hi2[:-lag]]
    fl_then = np.r_[np.full(lag, np.inf), fl2[:-lag]]
    rising = (hi2 >= hi_then + rise_db) | (fl2 >= 1.25 * fl_then)
    return bass_out & rising


def segments(mask, min_gap=10, min_len=5):
    """[(start, end)] of runs of True in a 5 Hz mask (end exclusive), merging
    runs closer than `min_gap` steps and dropping ones shorter than `min_len`."""
    m = np.r_[False, mask, False]
    a, b = np.flatnonzero(m[1:] & ~m[:-1]), np.flatnonzero(~m[1:] & m[:-1])
    out = []
    for s, e in zip(a, b):
        if out and s - out[-1][1] < min_gap:
            out[-1][1] = e
        else:
            out.append([s, e])
    return [(s, e) for s, e in out if e - s >= min_len]


def repeat_pairs(logmel5, span=16, cont=8, hi=0.75, lo=0.25, max_pairs=4):
    """Within-track repeated sections whose continuations differ. NON-CAUSAL.

    Texture per second = mean and std of the 64 mel bands, standardised per
    track; similarity = cosine. Returns rows (i, j, span, rep, con) in
    seconds: [i, i+span) and [j, j+span) are similar on average along the
    diagonal (rep >= hi) while the `cont` seconds after them are not
    (con <= lo); j >= i + span + cont so nothing overlaps."""
    n = len(logmel5) // 5
    x = logmel5[: n * 5].reshape(n, 5, -1).astype(np.float64)
    f = np.concatenate([x.mean(1), x.std(1)], 1)
    f = (f - f.mean(0)) / (f.std(0) + 1e-6)
    f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-9
    S = f @ f.T
    m = n - span - cont
    if m <= 0:
        return np.zeros((0, 5), np.float32)
    rep = sum(S[k : k + m, k : k + m] for k in range(span)) / span
    con = sum(S[span + k : span + k + m, span + k : span + k + m] for k in range(cont)) / cont
    i, j = np.indices(rep.shape)
    score = np.where((j >= i + span + cont) & (rep >= hi) & (con <= lo), rep - con, -np.inf)
    out = []
    for flat in np.argsort(-score, axis=None)[: 50 * max_pairs]:
        a, b = divmod(int(flat), m)
        if not np.isfinite(score[a, b]) or len(out) == max_pairs:
            break
        if all(min(abs(a - p[0]), abs(b - p[1]), abs(a - p[1]), abs(b - p[0])) >= span for p in out):
            out.append((a, b, span, rep[a, b], con[a, b]))
    return np.array(out, np.float32).reshape(-1, 5)
