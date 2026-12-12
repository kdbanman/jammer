"""E3: the differentiable body and its causal controller (docs/e3-body.md).

Physics, per coordinate i, at 50 Hz with unit mass:

    q''_i = -k_i(t) q_i - c_i(t) q'_i + g_i u_i(t)

integrated with semi-implicit Euler (velocity first, damping treated
implicitly, then position with the new velocity). u = tanh(.) comes from the
fast pathway; k and c come only from the slow pathway, through a 1 s leaky
integrator and fixed bounds.

Timing conventions (frame t is audio time t / 50 s):

- column c of `fast[t]` is used by the controller at frame t + fast_lags[c]
  (default FAST_LAG = 6 frames, 120 ms, for every column; the export data
  passes 1 frame for acoustic columns and 6 for the LM columns).
- `slow[j]` summarises audio up to the end of 5 Hz step j (frames
  < 10 (j + 1)) and is used during step j + 1, i.e. frames
  10 (j + 1) .. 10 (j + 2) - 1 (one step late, zero-order hold).
- `q[t]` is the body state after the update of frame t; it depends on
  fast[<= t - lag] and slow[<= t // 10 - 1] only.
"""

import math

import numpy as np
import torch
import torch.nn as nn

FPS = 50
DT = 1.0 / FPS
N_COORD = 16
FAST_LAG = 6  # frames (120 ms)
SLOW_EVERY = 10  # frames per 5 Hz step

# Natural frequency (Hz) of each coordinate at mid stiffness. Limbs (0-12)
# are log-spaced; the expressive scalars (13-15) are slow. Stiffness can
# scale k by STIFF_RANGE, i.e. frequency by sqrt of that, so the reachable
# natural frequencies span 0.5-4 Hz.
F_MID = np.concatenate([np.geomspace(0.8, 2.8, 13), [0.7, 1.0, 1.4]])
STIFF_RANGE = (0.5, 2.0)  # multiplier on k_mid
ZETA_RANGE = (0.25, 1.0)  # damping ratio; c = 2 zeta sqrt(k)
# Control gain as a fraction of k_mid: the static deflection for u = 1 is
# 0.75 at mid stiffness (1.5 at the softest, 0.375 at the stiffest). The
# worst case (u = sign(q') at the softest, least damped setting) settles at
# about 1.5 * 2 / (pi * 0.25) = 3.8; trained motion stays well inside that.
GAIN = 0.75
KC_TAU = 1.0  # s, leaky integrator on stiffness / damping targets


class Body(nn.Module):
    """Controller + body. `unroll` is the batched training path; `BodyStream`
    is the frame-by-frame path. Both always start from rest.

    use_slow=False is the reactive-body ablation: the slow features are not
    an input at all. The slow pathway itself is kept (same capacity, same
    actuated stiffness and damping, same 5 Hz clock, same one-step lag) but
    is fed the 5 Hz block means of the lagged fast features instead. Fixing
    stiffness at mid-range would remove an output channel as well as an
    information source, so a full-vs-reactive gap could come from either;
    this way the two bodies differ only in what they are told.
    """

    def __init__(self, n_fast, n_slow, use_slow=True, fast_lags=None, hidden_fast=128, hidden_slow=64):
        super().__init__()
        self.n_fast, self.n_slow, self.use_slow = n_fast, n_slow, use_slow
        self.fast_lags = [FAST_LAG] * n_fast if fast_lags is None else [int(x) for x in fast_lags]
        assert len(self.fast_lags) == n_fast and min(self.fast_lags) >= 1
        self.slow_cell = nn.GRUCell(n_slow if use_slow else n_fast, hidden_slow)
        self.fast_cell = nn.GRUCell(n_fast + hidden_slow + 2 * N_COORD, hidden_fast)
        self.u_head = nn.Linear(hidden_fast, N_COORD)
        self.kc_head = nn.Linear(hidden_slow, 2 * N_COORD)
        k_mid = (2 * math.pi * F_MID) ** 2
        self.register_buffer("k_mid", torch.tensor(k_mid, dtype=torch.float32))
        self.register_buffer("gain", torch.tensor(GAIN * k_mid, dtype=torch.float32))

    # -- state ------------------------------------------------------------
    def init_state(self, batch):
        z = lambda n: torch.zeros(batch, n, device=self.k_mid.device)
        return dict(
            q=z(N_COORD),
            v=z(N_COORD),
            kc=z(2 * N_COORD) + 0.5,  # stiffness, damping in [0, 1]; mid-range at rest
            kc_target=z(2 * N_COORD) + 0.5,
            hf=z(self.fast_cell.hidden_size),
            hs=z(self.slow_cell.hidden_size),
        )

    def stiffness_damping(self, kc):
        s, z = kc[:, :N_COORD], kc[:, N_COORD:]
        lo, hi = math.log(STIFF_RANGE[0]), math.log(STIFF_RANGE[1])
        k = self.k_mid * torch.exp(lo + (hi - lo) * s)
        zeta = ZETA_RANGE[0] + (ZETA_RANGE[1] - ZETA_RANGE[0]) * z
        return k, 2 * zeta * torch.sqrt(k)

    def physics(self, q, v, kc, u):
        k, c = self.stiffness_damping(kc)
        v = (v + DT * (-k * q + self.gain * u)) / (1 + DT * c)
        return q + DT * v, v

    # -- one step of each clock --------------------------------------------
    def slow_step(self, st, slow_in):
        """Called at the first frame of every 5 Hz step with the (already
        lagged) slow input."""
        hs = self.slow_cell(slow_in, st["hs"])
        return {**st, "hs": hs, "kc_target": torch.sigmoid(self.kc_head(hs))}

    def fast_step(self, st, fast_in):
        """One 50 Hz frame with the (already lagged) fast input. Returns the
        new state and the control u."""
        kc = st["kc"] + (DT / KC_TAU) * (st["kc_target"] - st["kc"])
        x = torch.cat([fast_in, st["hs"], st["q"], 0.1 * st["v"]], dim=1)
        hf = self.fast_cell(x, st["hf"])
        u = torch.tanh(self.u_head(hf))
        q, v = self.physics(st["q"], st["v"], kc, u)
        return {**st, "q": q, "v": v, "kc": kc, "hf": hf}, u

    # -- batched unroll -----------------------------------------------------
    def lagged_inputs(self, fast, slow):
        """fast[B,L,F], slow[B,>=ceil(L/10),S] aligned to the same start ->
        what the controller sees: fast_in[B,L,F], slow_in[B,ceil(L/10),.]."""
        B, L, F = fast.shape
        n5 = -(-L // SLOW_EVERY)
        fast_in = lag_fast(fast, self.fast_lags)
        if self.use_slow:
            src = slow[:, :n5]
        else:
            pad = n5 * SLOW_EVERY - L
            x = torch.cat([fast_in, fast_in.new_zeros(B, pad, F)], 1) if pad else fast_in
            src = x.view(B, n5, SLOW_EVERY, F).mean(2)
        slow_in = torch.cat([src.new_zeros(B, 1, src.shape[2]), src[:, : n5 - 1]], 1)
        return fast_in, slow_in

    def unroll(self, fast, slow=None, warm=0, start=None):
        """From rest. warm: the first `warm` frames are a warm-up run without
        gradient and not returned (outputs cover frames >= warm). start[B]
        (<= warm): sample i is held at rest until its frame start[i], for
        sequences zero-padded at the front because the track begins there.
 Returns dict of [B,L,.] tensors: q, v, u, stiff (the
        stiffness coordinates in [0,1]), damp (same for damping) and fast_in
        (the lagged fast features the controller received)."""
        fast_in, slow_in = self.lagged_inputs(fast, slow)
        st = rest = self.init_state(fast.shape[0])
        hold = int(start.max()) if start is not None else 0
        out = {k: [] for k in ("q", "v", "u", "kc")}
        grad = torch.is_grad_enabled()
        for t in range(fast.shape[1]):
            with torch.set_grad_enabled(grad and t >= warm):
                if t % SLOW_EVERY == 0:
                    st = self.slow_step(st, slow_in[:, t // SLOW_EVERY])
                st, u = self.fast_step(st, fast_in[:, t])
                if t < hold:  # not started yet: back to rest
                    keep = (t < start)[:, None]
                    st = {k: torch.where(keep, rest[k], v) for k, v in st.items()}
            if t < warm:
                continue
            out["q"].append(st["q"])
            out["v"].append(st["v"])
            out["u"].append(u)
            out["kc"].append(st["kc"])
        out = {k: torch.stack(v, 1) for k, v in out.items()}
        out["fast_in"] = fast_in[:, warm:]
        kc = out.pop("kc")
        out["stiff"], out["damp"] = kc[..., :N_COORD], kc[..., N_COORD:]
        return out


def lag_fast(fast, lags):
    """fast[B, L, F] -> what is available at each frame: column c delayed by
    lags[c] frames, zeros before the start."""
    out = torch.zeros_like(fast)
    L = fast.shape[1]
    for lag in set(lags):
        cols = [c for c, x in enumerate(lags) if x == lag]
        if lag < L:
            out[:, lag:, cols] = fast[:, : L - lag, cols]
    return out


class BodyStream:
    """Frame-by-frame inference for one stream. Feed the *current* feature
    frames as they are computed; the lags are applied here.

        s = BodyStream(body)
        for t in range(T):
            slow_t = slow[t // 10] if t % 10 == 9 else None   # just completed
            q, aux = s.step(fast[t], slow_t)
    """

    def __init__(self, body):
        self.body = body
        self.st = body.init_state(1)
        self.t = 0
        lags = torch.tensor(body.fast_lags)
        self.hist = torch.zeros(int(lags.max()) + 1, body.n_fast)  # last row = current frame
        self.rows = len(self.hist) - 1 - lags
        self.pending_slow = None  # completed during the current 5 Hz step
        self.block = []  # lagged fast frames of the current 5 Hz step (reactive body)

    @torch.no_grad()
    def step(self, fast_t, slow_done=None):
        """fast_t[F]: features of frame t. slow_done[S]: the slow feature
        vector whose 5 Hz step ends with frame t (pass it on frames with
        t % 10 == 9), else None. Returns q[16] and a dict of scalars."""
        b = self.body
        self.hist = torch.cat([self.hist[1:], torch.as_tensor(fast_t, dtype=torch.float32)[None]])
        fast_in = self.hist[self.rows, torch.arange(b.n_fast)]
        if self.t % SLOW_EVERY == 0:
            if b.use_slow:
                x = self.pending_slow if self.pending_slow is not None else torch.zeros(b.n_slow)
            else:
                x = torch.stack(self.block).mean(0) if self.block else torch.zeros(b.n_fast)
            self.st = b.slow_step(self.st, x[None])
            self.pending_slow, self.block = None, []
        self.block.append(fast_in)
        self.st, u = b.fast_step(self.st, fast_in[None])
        if slow_done is not None:
            self.pending_slow = torch.as_tensor(slow_done, dtype=torch.float32)
        self.t += 1
        aux = dict(
            tension=float(self.st["kc"][0, :N_COORD].mean()),
            effort=float((u**2).mean()),
            speed=float(self.st["v"].norm()),
        )
        return self.st["q"][0].clone(), aux


def rollout_stream(body, fast, slow):
    """Whole track through BodyStream. fast[T,F], slow[T//10,S] (tensors or
    arrays). Returns q[T,16], tension[T], effort[T] as float32 arrays."""
    s = BodyStream(body)
    q, ten, eff = [], [], []
    for t in range(len(fast)):
        j = t // SLOW_EVERY
        done = slow[j] if (t % SLOW_EVERY == SLOW_EVERY - 1 and slow is not None and j < len(slow)) else None
        qt, aux = s.step(fast[t], done)
        q.append(qt.numpy())
        ten.append(aux["tension"])
        eff.append(aux["effort"])
    return np.stack(q).astype(np.float32), np.array(ten, np.float32), np.array(eff, np.float32)
