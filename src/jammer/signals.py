"""Causal per-frame signals from a frozen MusicGen language model.

Everything is indexed by EnCodec frame t (50 Hz; frame t covers samples
[640 t, 640 (t+1)) of the 32 kHz mono signal).

Causality, exactly:

* EnCodec's encoder uses non-causal convolutions, so the tokens of frame t
  depend on audio up to ENC_LOOKAHEAD frames past t (measured, see
  tests/test_signals.py). That is a fixed latency of the tokeniser.
* hidden[t] is the decoder state at the position that predicts codebook 0 of
  frame t. It has seen tokens of frames < t only.
* nll[t, k] / entropy[t, k] describe the model's distribution for codebook k
  of frame t. MusicGen's delay pattern conditions codebook k on codebooks
  j < k up to frame t + k - 1 - j, so k = 0 and k = 1 see nothing past frame t
  (k = 1 sees codebook 0 of frame t itself); k = 2 and k = 3 additionally see
  1 and 2 later frames of the coarser codebooks. This is the model's own
  factorisation; total latency of nll[t] is therefore <= 2 frames (40 ms) plus
  the tokeniser lookahead.
* The acoustic features use only samples up to the end of frame t.
"""

import time

import librosa
import numpy as np
import torch

MODEL = "facebook/musicgen-small"
SR = 32000
HOP = 640  # samples per frame -> 50 Hz
FRAME_RATE = SR / HOP
ENC_LOOKAHEAD = 4  # frames of future audio the tokeniser can see (measured: 3.73)
N_FFT = 2048
N_MELS = 64
LOW_HZ = 150.0


def load_model(name=MODEL, threads=4):
    from transformers import MusicgenForConditionalGeneration

    torch.set_num_threads(threads)
    return MusicgenForConditionalGeneration.from_pretrained(name).eval()


def load_audio(path):
    """Mono float32 at 32 kHz, trimmed to a whole number of frames."""
    y, _ = librosa.load(path, sr=SR, mono=True)
    return y[: len(y) // HOP * HOP].astype(np.float32)


@torch.inference_mode()
def encode(model, audio, chunk=1500, left=250, right=ENC_LOOKAHEAD):
    """audio[n] -> codes[K, T] (int64). Chunked on a fixed frame grid to bound
    memory; each chunk gets `left` frames of past context (for the encoder's
    LSTM) and `right` frames of future context (>= the conv receptive field)."""
    T = len(audio) // HOP
    x = torch.from_numpy(audio)
    out = []
    for a in range(0, T, chunk):
        b = min(a + chunk, T)
        lo, hi = max(a - left, 0), min(b + right, T)
        codes = model.audio_encoder.encode(x[None, None, lo * HOP : hi * HOP]).audio_codes
        out.append(codes[0, 0, :, a - lo : b - lo])
    return torch.cat(out, dim=1)


@torch.inference_mode()
def window_logp(model, codes, layers=()):
    """Teacher-force one window of codes[K, n]. Returns logp[n, K, V], the
    model's log-distribution for every codebook of every frame, and
    hidden[n, len(layers), D]."""
    dec = model.decoder
    K, n = codes.shape
    pad = dec.config.pad_token_id
    S = n + K - 1
    # Delay pattern: step s holds codebook k of frame s - k. The decoder input
    # is that sequence shifted right by one with a BOS (= pad) column, so the
    # logits at position p, codebook k, predict frame p - k from steps < p.
    inp = torch.full((K, S), pad, dtype=torch.long)
    for k in range(K):
        inp[k, k + 1 : min(k + 1 + n, S)] = codes[k, : S - k - 1]
    # Null conditioning, as in the model's own unconditional generation path:
    # a single zero encoder state that is masked out.
    o = dec(
        input_ids=inp,
        encoder_hidden_states=torch.zeros(1, 1, dec.config.hidden_size),
        encoder_attention_mask=torch.zeros(1, 1, dtype=torch.long),
        output_hidden_states=True,
    )
    logp = torch.log_softmax(o.logits.double(), dim=-1)  # [K, S, V] for batch 1
    logp = torch.stack([logp[k, k : k + n] for k in range(K)], dim=1)
    hid = torch.stack([o.hidden_states[l][0, :n] for l in layers], dim=1) if len(layers) else None
    return logp, hid


def score_window(model, codes, layers):
    """nll[n, K], entropy[n, K] (nats) and hidden[n, len(layers), D] for one
    window of codes[K, n]."""
    logp, hid = window_logp(model, codes, layers)
    nll = -logp.gather(2, codes.T[:, :, None])[:, :, 0]
    ent = -(logp.exp() * logp).sum(-1)
    return nll.float(), ent.float(), hid


def score(model, codes, window=1500, hop=500, layers=None, progress=False):
    """Sliding-window teacher forcing over codes[K, T].

    Window i starts at frame i*hop and contributes its last `hop` frames (the
    first window contributes all of its frames), so every frame from `window`
    on is predicted with >= window - hop frames of context. Each window is
    extended by K - 1 frames so the delayed codebooks of kept frames are
    conditioned on real tokens."""
    K, T = codes.shape
    L = model.decoder.config.num_hidden_layers
    layers = [L // 2, L] if layers is None else list(layers)
    nll = np.zeros((T, K), np.float32)
    ent = np.zeros((T, K), np.float32)
    hid = np.zeros((T, len(layers), model.decoder.config.hidden_size), np.float16)
    a = 0
    while True:
        b = min(a + window, T)
        w = codes[:, a : min(b + K - 1, T)]
        n_, e_, h_ = score_window(model, w, layers)
        k0 = 0 if a == 0 else window - hop  # first kept frame, window-relative
        nll[a + k0 : b] = n_[k0 : b - a].numpy()
        ent[a + k0 : b] = e_[k0 : b - a].numpy()
        hid[a + k0 : b] = h_[k0 : b - a].numpy().astype(np.float16)
        if progress:
            print(f"  frames {a + k0}-{b} / {T}", flush=True)
        if b >= T:
            break
        a += hop
    return nll, ent, hid, layers


def acoustic_features(audio):
    """Causal 50 Hz features: the analysis window of frame t ends at the last
    sample of frame t. Returns logmel[T, 64] (dB), rms[T], lowband[T] (dB,
    power below 150 Hz), flux[T] (half-wave rectified log-mel difference)."""
    T = len(audio) // HOP
    x = np.concatenate([np.zeros(N_FFT - HOP, np.float32), audio])
    frames = np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::HOP][:T]
    spec = np.abs(np.fft.rfft(frames * np.hanning(N_FFT).astype(np.float32), axis=1)) ** 2
    mel = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS)
    logmel = 10 * np.log10(spec @ mel.T + 1e-10)
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
    lowband = 10 * np.log10(spec[:, (freqs > 20) & (freqs < LOW_HZ)].sum(1) + 1e-10)
    rms = np.sqrt((audio[: T * HOP].reshape(T, HOP) ** 2).mean(1))
    flux = np.r_[0.0, np.maximum(np.diff(logmel, axis=0), 0).mean(1)]
    return {
        "logmel": logmel.astype(np.float32),
        "rms": rms.astype(np.float32),
        "lowband": lowband.astype(np.float32),
        "flux": flux.astype(np.float32),
    }


def extract(model, audio, window=1500, hop=500, layers=None, progress=False):
    """Everything for one track, as a dict ready for np.savez."""
    t0 = time.time()
    codes = encode(model, audio)
    t1 = time.time()
    nll, ent, hid, layers = score(model, codes, window, hop, layers, progress)
    t2 = time.time()
    out = {
        "nll": nll,
        "entropy": ent,
        "codes": codes.numpy().T.astype(np.int16),
        "hidden_layers": np.array(layers),
        "sample_rate": SR,
        "frame_rate": FRAME_RATE,
        "model": MODEL,
        "window": window,
        "hop": hop,
        "enc_lookahead_frames": ENC_LOOKAHEAD,
        "seconds_encode": t1 - t0,
        "seconds_lm": t2 - t1,
    }
    for i, l in enumerate(layers):
        out[f"hidden_l{l}"] = hid[:, i]
    out.update(acoustic_features(audio))
    return out
