"""5 Hz pooled features and the availability rule.

Pooled step s is the mean over 50 Hz frames [10 s, 10 s + 10) and has nominal
time (s + 1) * 0.2 s, the end of its last frame. Every 50 Hz feature depends
on audio up to <= 120 ms past its frame (tokeniser lookahead plus the delay
pattern), so a pooled step is complete 0.12 s after its nominal time. We
treat *every* feature of step s as available one step later: a forecast made
at step t (time (t + 1) * 0.2 s) may read steps <= t - 1 only. `shift` applies
that rule; nothing else in the code base may build model inputs."""

import numpy as np

from .analysis import centroid

POOL = 10
RATE = 5.0
FLOOR_DB = -50.0  # 50 Hz dB values are clipped here before pooling (digital silence is -100)


def pool(x, how="mean"):
    n = len(x) // POOL
    x = x[: n * POOL].reshape((n, POOL) + x.shape[1:])
    return (x.max(1) if how == "max" else x.mean(1)).astype(np.float32)


def pool_acoustic(ac):
    """50 Hz acoustic dict (signals.acoustic_features) -> 5 Hz dict."""
    logmel = np.maximum(ac["logmel"].astype(np.float32), FLOOR_DB)
    return {
        "logmel": pool(logmel),
        "rms_db": pool(20 * np.log10(ac["rms"] + 1e-5)),
        "lowband": pool(np.maximum(ac["lowband"], FLOOR_DB)),
        "flux": pool(ac["flux"]),
        "flux_max": pool(ac["flux"], "max"),
        "centroid": pool(np.log(centroid(logmel) + 1.0)),
    }


def pool_lm(nll, ent, hid):
    """50 Hz LM signals -> 5 Hz dict; hidden[T, 2, D] -> h_mid, h_last (float16)."""
    h = pool(hid.astype(np.float32))
    return {"nll": pool(nll), "entropy": pool(ent),
            "h_mid": h[:, 0].astype(np.float16), "h_last": h[:, 1].astype(np.float16)}


def shift(x):
    """Availability shift along axis 0: out[t] = x[t - 1], out[0] = 0."""
    out = np.zeros_like(x)
    out[1:] = x[:-1]
    return out
