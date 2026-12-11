"""Forecasting models for E1/E2: targets, inputs and the four networks.

A track is a dict of 5 Hz arrays (see pooled.py). `inputs` applies the
availability shift, so a model output at step t is a function of features
with nominal step <= t - 1. tests/test_forecast.py checks this end to end."""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .pooled import RATE, shift

WINDOWS = [(0, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 32)]  # (a, b] seconds ahead
PAST = 10  # steps (2 s) of available past the change is measured against
ND = 9  # descriptor dims
SPANS = (5, 20, 80)  # 1, 4, 16 s
AC_KEYS = ("logmel", "rms_db", "lowband", "flux", "flux_max", "centroid")
CONTEXT = 1024


def acoustic(tr):
    """[T, 69] raw acoustic features of a 5 Hz track dict."""
    return np.concatenate([tr[k] if tr[k].ndim == 2 else tr[k][:, None] for k in AC_KEYS], 1).astype(np.float32)


def descriptor(tr):
    """[T, 9]: 8 coarse log-mel bands (dB) and spectral flux. Not yet z-scored."""
    return np.concatenate([tr["logmel"].reshape(len(tr["logmel"]), 8, 8).mean(2), tr["flux"][:, None]], 1).astype(np.float32)


def targets(dz, drops=()):
    """dz[T, 9] z-scored descriptor -> y[T, 6, 9], valid[T, 6], drop[T, 6].

    At step t (time (t + 1) / 5 s): y = mean of dz over steps t+1+5a .. t+5b
    minus mean of dz over the available past, steps t-10 .. t-1. A window is
    valid if it ends inside the track and t >= 10. drop[t, w] = 1 if a drop
    onset time lies in (now + a, now + b]."""
    T = len(dz)
    c = np.concatenate([np.zeros((1, dz.shape[1])), np.cumsum(dz.astype(np.float64), 0)])
    t = np.arange(T)
    y = np.zeros((T, len(WINDOWS), dz.shape[1]), np.float32)
    valid = np.zeros((T, len(WINDOWS)), bool)
    drop = np.zeros((T, len(WINDOWS)), np.float32)
    past = (c[t] - c[np.maximum(t - PAST, 0)]) / PAST
    now = (t + 1) / RATE
    for w, (a, b) in enumerate(WINDOWS):
        lo, hi = t + 1 + int(a * RATE), t + 1 + int(b * RATE)  # steps [lo, hi)
        ok = (hi <= T) & (t >= PAST)
        y[ok, w] = ((c[hi[ok]] - c[lo[ok]]) / (hi[ok] - lo[ok])[:, None] - past[ok]).astype(np.float32)
        valid[:, w] = ok
        for d in drops:
            drop[(d > now + a) & (d <= now + b), w] = 1
    return y, valid, drop


def time_features(T):
    s = np.arange(T, dtype=np.float32) / RATE
    return np.stack([np.log1p(s) / 6.0, s / 600.0], 1)


def summarise(x, spans=SPANS):
    """Causal summaries of x[B, L, F]: the current row plus mean, std and
    change (slope times span) over the trailing `spans` rows, truncated at
    the start. Returns [B, L, F * (1 + 3 * len(spans))]."""
    B, L, _ = x.shape
    xd = x.double()
    i = torch.arange(L, device=x.device, dtype=torch.float64)[None, :, None]
    z = torch.zeros_like(xd[:, :1])
    c1 = torch.cat([z, xd.cumsum(1)], 1)
    c2 = torch.cat([z, (xd * xd).cumsum(1)], 1)
    ci = torch.cat([z, (xd * i).cumsum(1)], 1)
    t = torch.arange(L, device=x.device)
    out = [x]
    for n in spans:
        lo = (t + 1 - n).clamp(min=0)
        m = (t + 1 - lo).double()[None, :, None]
        s1 = c1[:, t + 1] - c1[:, lo]
        mean = s1 / m
        var = ((c2[:, t + 1] - c2[:, lo]) / m - mean**2).clamp(min=0)
        imean = (t.double()[None, :, None] + lo.double()[None, :, None]) / 2
        slope = (ci[:, t + 1] - ci[:, lo] - imean * s1) / (m * (m * m - 1) / 12).clamp(min=1)
        out += [mean.float(), var.sqrt().float(), (slope * n).float()]
    return torch.cat(out, -1)


def _summary(a):
    return summarise(torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None])[0].numpy().astype(np.float16)


def inputs(ac_z, lm_z=None, h_z=None, extra=None):
    """Model inputs for one track, with the availability shift applied.
    ac_z[T, 69], lm_z[T, 8], h_z[T, 2048] are z-scored features at their
    nominal steps. Returns a dict whose row t is usable at step t:
    "ac" = summaries (last 1 / 4 / 16 s) of the acoustic features plus two
    elapsed-time features, "lm" = the same summaries of nll / entropy,
    "h" = the LM hidden states (mid and last layer). `extra[T, n]` (already
    aligned to forecast steps, e.g. the oracle grid features) is appended to "ac"."""
    x = {"ac": np.concatenate([_summary(shift(ac_z)), time_features(len(ac_z)).astype(np.float16)], 1)}
    if extra is not None:
        x["ac"] = np.concatenate([x["ac"], extra.astype(np.float16)], 1)
    if lm_z is not None:
        x["lm"] = _summary(shift(lm_z))
        x["h"] = shift(h_z)
    return x


def trailing_mean(x, n):
    c = torch.cat([torch.zeros_like(x[:, :1]), x.cumsum(1)], 1)
    t = torch.arange(x.shape[1], device=x.device)
    lo = (t + 1 - n).clamp(min=0)
    return (c[:, t + 1] - c[:, lo]) / (t + 1 - lo)[None, :, None]


class Heads(nn.Module):
    """Gaussian mean / log-variance per target and a drop logit per window."""

    def __init__(self, d):
        super().__init__()
        self.out = nn.Linear(d, len(WINDOWS) * (2 * ND + 1))

    def forward(self, z):
        o = self.out(z).float()
        W = len(WINDOWS)
        mu = o[..., : W * ND].reshape(*o.shape[:-1], W, ND)
        logvar = o[..., W * ND : 2 * W * ND].reshape(*o.shape[:-1], W, ND).clamp(-7, 5)
        return mu, logvar, o[..., 2 * W * ND :]


class Short(nn.Module):
    """MLP on the causal summaries of the last 1 / 4 / 16 s. With lm=True it
    also reads the frozen LM: current hidden states (mid + last layer), their
    mean over the past 4 s, and the summaries of nll / entropy."""

    def __init__(self, n_ac, lm=False, n_lm=80, n_h=2048, width=512, p=0.2, hp=0.3, hd=128):
        super().__init__()
        n = n_ac
        if lm:
            self.hproj = nn.Sequential(nn.Dropout(hp), nn.Linear(2 * n_h, hd))
            n += n_lm + hd
        self.lm = lm
        self.mlp = nn.Sequential(nn.Linear(n, width), nn.GELU(), nn.Dropout(p),
                                 nn.Linear(width, width), nn.GELU(), nn.Dropout(p))
        self.heads = Heads(width)

    def features(self, x):
        f = [x["ac"].float()]
        if self.lm:
            h = x["h"].float()
            f += [x["lm"].float(), self.hproj(torch.cat([h, trailing_mean(h, 20)], -1))]
        return torch.cat(f, -1)

    def forward(self, x):
        z = self.mlp(self.features(x))
        return self.heads(z) + (z,)


def rope(q, k):
    """Rotary position embedding on [B, H, L, D] queries and keys."""
    L, D = q.shape[-2], q.shape[-1]
    f = 1.0 / (10000 ** (torch.arange(0, D, 2, device=q.device).float() / D))
    a = torch.arange(L, device=q.device).float()[:, None] * f[None]
    cos, sin = a.cos().to(q.dtype), a.sin().to(q.dtype)

    def rot(x):
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)

    return rot(q), rot(k)


class Block(nn.Module):
    def __init__(self, d, heads, p):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(p)

    def forward(self, x, mask):
        B, L, d = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(B, L, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        q, k = rope(q, k)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, L, d)))
        return x + self.drop(self.mlp(self.n2(x)))


class Long(nn.Module):
    """A frozen, trained Short model plus a causal transformer (rotary
    positions, so a window may start anywhere) over the Short model's
    per-step state, optionally concatenated with its raw inputs. The
    transformer's output is added to the Short model's outputs through a
    zero-initialised layer, so before training Long equals Short and what it
    learns is only what attention over up to CONTEXT steps adds. Sequences
    longer than CONTEXT go through `predict`."""

    def __init__(self, short, d=256, layers=6, heads=4, p=0.2, raw=False, width=512):
        super().__init__()
        self.short = short.requires_grad_(False)
        self.raw = raw
        n = width
        if raw:
            self.rawdrop = nn.Dropout(0.3)
            n += short.mlp[0].in_features
        self.embed = nn.Linear(n, d)
        self.blocks = nn.ModuleList([Block(d, heads, p) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.delta = Heads(d)
        nn.init.zeros_(self.delta.out.weight)
        nn.init.zeros_(self.delta.out.bias)

    def train(self, mode=True):
        super().train(mode)
        self.short.eval()
        return self

    def forward(self, x):
        dev = x["ac"].device.type
        with torch.no_grad(), torch.autocast(dev, enabled=False):  # the frozen part stays in full precision
            f = self.short.features(x)
            z0 = self.short.mlp(f)
            mu, logvar, logit = self.short.heads(z0)
        z = self.embed(torch.cat([z0, self.rawdrop(f)], -1) if self.raw else z0)
        L = z.shape[1]
        i = torch.arange(L, device=z.device)
        mask = i[None, :] <= i[:, None]
        for b in self.blocks:
            z = b(z, mask)
        z = self.norm(z).float()
        with torch.autocast(dev, enabled=False):
            o = self.delta.out(z)
        W = len(WINDOWS)
        dmu = o[..., : W * ND].reshape(mu.shape)
        dlv = o[..., W * ND : 2 * W * ND].reshape(mu.shape)
        return mu + dmu, (logvar + dlv).clamp(-7, 5), logit + o[..., 2 * W * ND :], z


MODELS = ["A-short", "L-short", "A-long", "L-long"]
N_AC = 69 * (1 + 3 * len(SPANS)) + 2


def build(name, n_ac=None, **kw):
    """A-/L- = acoustic inputs only / plus frozen LM features; -short = MLP,
    -long = that MLP (to be loaded from a trained checkpoint, then frozen)
    plus the context transformer; a "+grid" suffix adds the oracle grid
    inputs (grid.N_GRID). `kw` goes to Long."""
    from .grid import N_GRID

    n_ac = n_ac or N_AC + (N_GRID if name.endswith("+grid") else 0)
    short = Short(n_ac, lm=name.startswith("L"))
    return short if "short" in name else Long(short, **kw)


@torch.no_grad()
def predict(model, x, context=CONTEXT, hop=128):
    """Outputs for whole tracks x (dict of [B, L, .]). Short models see the
    whole sequence (their receptive field is 16 s by construction). Long
    models run on windows of `context` steps every `hop` steps and keep each
    window's last `hop` outputs (the final window ends at the track end), so
    every step has context - hop < n <= context steps of context (or
    everything since the track start)."""
    L = x["ac"].shape[1]
    if isinstance(model, Short) or L <= context:
        return model(x)
    out, end = [model({k: v[:, :context] for k, v in x.items()})], context
    while end < L:
        b = min(end + hop, L)
        o = model({k: v[:, b - context : b] for k, v in x.items()})
        out.append(tuple(u[:, end - b :] for u in o))
        end = b
    return tuple(torch.cat(u, 1) for u in zip(*out))


def loss_fn(mu, logvar, logit, y, valid, drop):
    """Mean Gaussian NLL over valid targets + mean BCE over valid windows."""
    v = valid.float()
    nll = 0.5 * (logvar + (y - mu) ** 2 / logvar.exp() + math.log(2 * math.pi))
    g = (nll.mean(-1) * v).sum() / v.sum().clamp(min=1)
    b = (F.binary_cross_entropy_with_logits(logit, drop, reduction="none") * v).sum() / v.sum().clamp(min=1)
    return g + b, g, b
