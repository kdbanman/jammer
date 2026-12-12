"""Batched, device-aware versions of signals.encode / signals.score.

Same window grid and delay pattern as `signals` (which stays the tested CPU
reference); windows are padded to one length and run several at a time, and
the decoder may be in half precision. `cloud/features.py::check` compares
the two on real audio."""

import numpy as np
import torch

from . import signals as S


@torch.inference_mode()
def encode(model, audio, chunk=1500, left=250, right=S.ENC_LOOKAHEAD):
    """signals.encode on the model's device. Returns codes[K, T] there."""
    T = len(audio) // S.HOP
    x = torch.from_numpy(audio).to(model.device)
    out = []
    for a in range(0, T, chunk):
        b = min(a + chunk, T)
        lo, hi = max(a - left, 0), min(b + right, T)
        codes = model.audio_encoder.encode(x[None, None, lo * S.HOP : hi * S.HOP]).audio_codes
        out.append(codes[0, 0, :, a - lo : b - lo])
    return torch.cat(out, dim=1)


@torch.inference_mode()
def score(model, codes, window=1500, hop=500, layers=None, batch=16):
    """signals.score, `batch` windows per forward pass. codes[K, T] on the
    model's device. Returns nll[T, K], entropy[T, K] (float32) and
    hidden[T, len(layers), D] (float16) as numpy arrays, plus the layers."""
    dec = model.decoder
    K, T = codes.shape
    L, D, pad = dec.config.num_hidden_layers, dec.config.hidden_size, dec.config.pad_token_id
    layers = [L // 2, L] if layers is None else list(layers)
    dtype = next(dec.parameters()).dtype
    n = window + K - 1  # frames per window, incl. K-1 for the delayed codebooks
    S_ = n + K - 1
    starts = list(range(0, max(T - window, 0) + hop, hop))
    while len(starts) > 1 and starts[-2] + window >= T:
        starts.pop()
    padded = torch.full((K, starts[-1] + n), pad, dtype=torch.long, device=codes.device)
    padded[:, :T] = codes
    nll = np.zeros((T, K), np.float32)
    ent = np.zeros((T, K), np.float32)
    hid = np.zeros((T, len(layers), D), np.float16)
    for i in range(0, len(starts), batch):
        st = starts[i : i + batch]
        w = torch.stack([padded[:, a : a + n] for a in st])  # [B, K, n]
        B = len(st)
        inp = torch.full((B, K, S_), pad, dtype=torch.long, device=codes.device)
        for k in range(K):
            m = min(n, S_ - k - 1)
            inp[:, k, k + 1 : k + 1 + m] = w[:, k, :m]
        o = dec(
            input_ids=inp.reshape(B * K, S_),
            encoder_hidden_states=torch.zeros(B, 1, D, dtype=dtype, device=codes.device),
            encoder_attention_mask=torch.zeros(B, 1, dtype=torch.long, device=codes.device),
            output_hidden_states=True,
        )
        logits = o.logits.reshape(B, K, S_, -1)
        logp = torch.stack([torch.log_softmax(logits[:, k, k : k + n].float(), -1) for k in range(K)], 2)  # [B, n, K, V]
        tgt = w.permute(0, 2, 1).clamp(max=logp.shape[-1] - 1)
        nll_w = -logp.gather(3, tgt[..., None])[..., 0]
        ent_w = -(logp.exp() * logp).sum(-1)
        hid_w = torch.stack([o.hidden_states[l][:, :n] for l in layers], 2)  # [B, n, len(layers), D]
        for j, a in enumerate(st):
            b = min(a + window, T)
            k0 = 0 if a == 0 else window - hop
            nll[a + k0 : b] = nll_w[j, k0 : b - a].cpu().numpy()
            ent[a + k0 : b] = ent_w[j, k0 : b - a].cpu().numpy()
            hid[a + k0 : b] = hid_w[j, k0 : b - a].to(torch.float16).cpu().numpy()
    return nll, ent, hid, layers
