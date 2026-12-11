"""Sanity checks for jammer.signals. Slow-ish (loads the model); run with
`pytest -s tests/` after scripts/fetch_e0_tracks.sh."""

import glob

import numpy as np
import pytest
import torch

from jammer import signals as S

HOP, K = S.HOP, 4


@pytest.fixture(scope="module")
def model():
    return S.load_model()


@pytest.fixture(scope="module")
def music():
    files = sorted(glob.glob("data/audio/*.mp3"))
    if not files:
        pytest.skip("no audio; run scripts/fetch_e0_tracks.sh")
    y = S.load_audio(files[0])
    return y[60 * S.SR : 100 * S.SR]  # 40 s from inside the track


def test_encoder_lookahead(model):
    """The tokeniser's future receptive field is < ENC_LOOKAHEAD frames."""
    x = (torch.randn(1, 1, S.SR * 8) * 0.1).requires_grad_(True)
    t = 200
    model.audio_encoder.encoder(x)[0, :, t].abs().sum().backward()
    last = x.grad[0, 0].abs().nonzero()[-1].item()
    ahead = (last + 1 - (t + 1) * HOP) / HOP
    print(f"\nencoder future receptive field: {ahead:.2f} frames")
    assert 0 < ahead <= S.ENC_LOOKAHEAD


def test_causality(model, music):
    """Replacing the audio after frame T leaves everything before T unchanged,
    up to the documented latencies. Small windows so several are exercised."""
    T = 1200
    a = music.copy()
    b = music.copy()
    rng = np.random.default_rng(0)
    b[T * HOP :] = rng.normal(0, 0.1, len(b) - T * HOP).astype(np.float32)
    A = S.extract(model, a, window=600, hop=200)
    B = S.extract(model, b, window=600, hop=200)
    L = S.ENC_LOOKAHEAD
    d = lambda k, sl: float(np.abs(A[k][sl].astype(np.float64) - B[k][sl].astype(np.float64)).max())

    # acoustic features: strictly causal
    for k in ("logmel", "rms", "lowband", "flux"):
        assert d(k, slice(0, T)) == 0, k
    # tokens: unchanged before T - L
    assert d("codes", slice(0, T - L)) == 0
    # hidden[t] has seen frames < t only -> unchanged for t <= T - L
    for k in ("hidden_l12", "hidden_l24"):
        assert d(k, slice(0, T - L + 1)) <= 1e-5, k
    # nll / entropy of codebook k see coarser codebooks up to frame t + k - 1
    for k in range(K):
        end = T - L - max(k - 1, 0)
        sl = (slice(0, end), k)
        assert d("nll", sl) <= 1e-5 and d("entropy", sl) <= 1e-5, k
    # ... and the test has teeth: things do change after T
    assert d("nll", slice(T, None)) > 1 and d("hidden_l24", slice(T + 8, None)) > 0.1
    print(f"\ncausality: max |diff| before T: nll {d('nll', slice(0, T - L - 2)):.2e}, "
          f"hidden {d('hidden_l24', slice(0, T - L + 1)):.2e}; after T: nll {d('nll', slice(T, None)):.2f}")


def test_matches_generation(model):
    """Reference check of the delay-pattern and null-conditioning handling:
    tokens the model itself generates greedily (unconditional, through the
    library's own generate loop) must be the argmax of our teacher-forced
    distributions at every frame and codebook."""
    import types

    real_decode = model.audio_encoder.decode
    model.audio_encoder.decode = lambda codes, *a, **k: types.SimpleNamespace(audio_values=codes)
    try:
        with torch.inference_mode():
            g = model.generate(**model.get_unconditional_inputs(1), do_sample=False, max_new_tokens=153)
    finally:
        model.audio_encoder.decode = real_decode
    codes = g.reshape(K, -1)
    nll, ent, _ = S.score_window(model, codes, [12])
    # argmax == generated token  <=>  nll == -log max p
    n = codes.shape[1] - K  # the last frames lack their conditioning tokens
    print(f"\ngreedy self-generation: {codes.shape[1]} frames, mean nll/codebook {nll[:n].mean(0).numpy().round(3)}")
    assert float(nll[:n].max()) < np.log(2), "generated token is not the mode"
    assert float(nll[:n].mean()) < 0.2


def test_surprise_ordering(model, music):
    """Real music is far more predictable than its own tokens shuffled in
    time, and than the same music with codebooks 1-3 misaligned by one frame.
    White noise is reported but not asserted: it is a stationary texture that
    EnCodec maps to a handful of codebook-0 entries, so the model finds it
    about as predictable as dense music."""
    codes = S.encode(model, music[: 30 * S.SR])
    perm = torch.from_numpy(np.random.default_rng(0).permutation(codes.shape[1]))
    shifted = codes.clone()
    shifted[1:] = torch.roll(codes[1:], 1, dims=1)
    noise = np.random.default_rng(1).normal(0, 0.1, 30 * S.SR).astype(np.float32)
    total = lambda c: float(S.score(model, c)[0][250:].sum(1).mean())
    real, shuf, shif, wn = total(codes), total(codes[:, perm]), total(shifted), total(S.encode(model, noise))
    print(f"\nsurprise (nats/frame, 4 codebooks): real {real:.2f}, shuffled {shuf:.2f}, "
          f"misaligned {shif:.2f}, white noise {wn:.2f}, uniform {4 * np.log(2048):.2f}")
    assert real < 0.75 * shuf and real < 0.75 * shif
