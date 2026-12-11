"""Availability and causality of the forecasting models' inputs (CPU, no
data needed): changing features at nominal steps >= s must leave every
output at steps <= s untouched, and must change the output at step s + 1."""

import numpy as np
import pytest
import torch

from jammer import forecast as F


def track(T, seed):
    r = np.random.default_rng(seed)
    return r.normal(size=(T, 69)).astype(np.float32), r.normal(size=(T, 8)).astype(np.float32), r.normal(size=(T, 2048)).astype(np.float32)


def run(model, feats, context=64):
    x = {k: torch.from_numpy(v)[None] for k, v in F.inputs(*feats).items()}
    mu, logvar, logit, z = F.predict(model, x, context=context, hop=16)  # long models: sliding windows
    return torch.cat([mu.flatten(2), logvar.flatten(2), logit, z], -1)[0].numpy()


@pytest.mark.parametrize("name", list(F.MODELS))
def test_inputs_respect_availability(name):
    torch.manual_seed(0)
    T, s = 300, 200
    model = F.build(name, 71).eval()
    a = track(T, 0)
    b = tuple(x.copy() for x in a)
    for x, y in zip(b, track(T, 1)):
        x[s:] = y[s:]
    A, B = run(model, a), run(model, b)
    assert np.abs(A[: s + 1] - B[: s + 1]).max() < 1e-5
    assert np.abs(A[s + 1] - B[s + 1]).max() > 1e-4


def test_long_context_is_bounded():
    torch.manual_seed(0)
    model = F.build("A-long", 71).eval()
    a = track(300, 0)
    b = tuple(x.copy() for x in a)
    b[0][:100] += 1.0  # nominal steps < 100 reach inputs <= 100, i.e. outputs < 100 + 64
    A, B = run(model, a), run(model, b)
    assert np.abs(A[100 + 64 :] - B[100 + 64 :]).max() < 1e-5


def test_targets_use_only_the_future_and_available_past():
    r = np.random.default_rng(0)
    dz = r.normal(size=(400, 9)).astype(np.float32)
    y, valid, drop = F.targets(dz, drops=[40.1])
    t = 100
    assert np.allclose(y[t, 0], dz[t + 1 : t + 6].mean(0) - dz[t - 10 : t].mean(0), atol=1e-5)
    assert np.allclose(y[t, 3], dz[t + 21 : t + 41].mean(0) - dz[t - 10 : t].mean(0), atol=1e-5)
    assert valid[400 - 6, 0] and not valid[400 - 5, 0] and not valid[9, 0]
    now = (np.arange(400) + 1) / 5
    assert (drop[:, 2] == ((40.1 > now + 2) & (40.1 <= now + 4))).all()


def test_summarise_matches_direct_computation():
    torch.manual_seed(0)
    x = torch.randn(1, 120, 3)
    s = F.summarise(x)[0]
    t, n = 100, 20
    w = x[0, t - n + 1 : t + 1].double()
    i = torch.arange(n).double()[:, None]
    slope = ((i - i.mean()) * (w - w.mean(0))).sum(0) / ((i - i.mean()) ** 2).sum()
    k = 3 + 3 * 3  # current, then (mean, std, slope) of span 5, then span 20
    assert torch.allclose(s[t, k : k + 3], w.mean(0).float(), atol=1e-5)
    assert torch.allclose(s[t, k + 3 : k + 6], w.std(0, unbiased=False).float(), atol=1e-5)
    assert torch.allclose(s[t, k + 6 : k + 9], slope.float(), atol=1e-5)
