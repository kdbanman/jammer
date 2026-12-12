"""Small analysis helpers shared by the plotting scripts."""

import librosa
import numpy as np

FR = 50.0


def smooth(x, seconds, fr=FR):
    """Causal (trailing) moving average along axis 0: the value at t averages
    the last `seconds` up to and including t."""
    n = max(int(round(seconds * fr)), 1)
    c = np.cumsum(np.concatenate([np.zeros((1,) + x.shape[1:]), x.astype(np.float64)]), axis=0)
    i = np.arange(len(x)) + 1
    j = np.maximum(i - n, 0)
    return (c[i] - c[j]) / (i - j).reshape((-1,) + (1,) * (x.ndim - 1))


def before_after(x, seconds, fr=FR):
    """Mean of x over the `seconds` before t (exclusive) and from t on."""
    n = int(round(seconds * fr))
    c = np.cumsum(np.concatenate([np.zeros((1,) + x.shape[1:]), x.astype(np.float64)]), axis=0)
    T = len(x)
    t = np.arange(T)
    lo, hi = np.maximum(t - n, 0), np.minimum(t + n, T)
    shape = (-1,) + (1,) * (x.ndim - 1)
    before = (c[t] - c[lo]) / np.maximum(t - lo, 1).reshape(shape)
    after = (c[hi] - c[t]) / np.maximum(hi - t, 1).reshape(shape)
    return before, after


def detect_drops(lowband_db, fr=FR, span=4.0, min_jump=10.0, min_gap=8.0):
    """Candidate drop times (s). NON-CAUSAL, analysis only.

    A drop is a frame where mean low-band (<150 Hz) level over the next `span`
    seconds exceeds that of the previous `span` seconds by >= `min_jump` dB and
    reaches the track's typical level (within 3 dB of its median; these
    tracks spend most of their time in full sections). The
    strongest such frame within `min_gap` s wins; the time is then refined to
    the steepest 100 ms rise within +-1 s."""
    x = np.maximum(lowband_db, np.percentile(lowband_db, 90) - 40)
    before, after = before_after(x, span, fr)
    jump = after - before
    n = int(span * fr)
    ok = (jump >= min_jump) & (after >= np.median(x) - 3)
    ok[:n] = False
    ok[len(x) - n :] = False
    fast = smooth(x, 0.1, fr)
    rise = np.r_[np.zeros(5), fast[5:] - fast[:-5]]
    drops = []
    for i in np.argsort(-jump):
        if jump[i] < min_jump:
            break
        if not ok[i]:
            continue
        if all(abs(i - d) >= min_gap * fr for d in drops):
            drops.append(i)
    w = int(fr)
    refined = sorted(max(i - w, 0) + int(np.argmax(rise[max(i - w, 0) : i + w])) - 4 for i in drops)
    return [float(round(i / fr, 2)) for i in refined]


def novelty(hidden, seconds=4.0, fr=FR):
    """Cosine distance between the mean hidden state of the previous and the
    next `seconds`. NON-CAUSAL, analysis only."""
    h = hidden.astype(np.float32)
    before, after = before_after(h, seconds, fr)
    cos = (before * after).sum(1) / (np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1) + 1e-9)
    out = 1 - cos
    n = int(seconds * fr)
    out[:n] = np.nan
    out[len(out) - n :] = np.nan
    return out


def centroid(logmel_db, sr=32000):
    """Spectral centroid (Hz) from the log-mel spectrogram."""
    p = 10 ** (logmel_db / 10)
    f = librosa.mel_frequencies(n_mels=logmel_db.shape[1], fmin=0, fmax=sr / 2)
    return (p * f).sum(1) / (p.sum(1) + 1e-12)
