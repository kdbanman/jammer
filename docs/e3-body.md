# E3 — the body (design spec)

The dance is a small damped dynamical system, driven causally by music
features, trained so that **its motion alone identifies the music — both what
is playing now and what is about to play**. A fixed renderer draws the body in
screen space. Learned: the controller. Fixed: the physics form and renderer.

## Interfaces (shared by trainer and renderer)

- **Trajectory file** (`.npz`): `q[T,16] float32` body coordinates at
  `fps = 50`, nominally within about ±1.5; `aux_*[T]` optional scalar tracks
  (e.g. `aux_tension`, `aux_effort`); `fps`; `name`. Time 0 is audio time 0.
- **Coordinates are semantics-free for the trainer.** The renderer assigns
  them to a morphology. Coordinates 0–12 are "limb" DOFs, 13–15 are
  "expressive" scalars the renderer may map to breath/scale, glow, hue.

## Physics

Per coordinate *i*, semi-implicit Euler at 50 Hz:

    m q̈_i = −k_i(t) q_i − c_i(t) q̇_i + g · u_i(t)

- `u ∈ [−1, 1]^16` — fast control (tanh), from a causal controller.
- `k, c` — stiffness and damping, modulated only by the controller's *slow*
  pathway, within fixed bounds (so the body can tense and relax over
  seconds, but not teleport).
- An effort budget penalises mean `u²`.

## Controller inputs (all causal)

- **Fast, 50 Hz:** coarse log-mel bands, flux, rms, low-band energy, LM
  surprise. Treated as available 120 ms late.
- **Slow, 5 Hz (held):** E2 forecasts — predicted change mean/log-variance
  per future window, drop probabilities, E2 hidden state. Available one
  step (0.2 s) late. Until E2 exports exist, a stand-in of long-window
  acoustic statistics is used.

## Objective

An observer sees only a noisy, 25 Hz window of motion (4 s). Two InfoNCE
terms:

- **now:** the motion window must identify the music of the same 4 s;
- **next:** the motion window must identify the music of the *following* 8 s.

Negatives are in-batch, half from the same track at other times, so the
motion must separate one part of a song from another — including one
repetition of a section from the next. Observation noise plus the effort
budget push information into large, legible movements rather than tiny
wiggles.

## What counts as a result

- *next*-retrieval accuracy on held-out tracks for the full body vs a
  **reactive body** (same training, slow/forecast inputs removed) vs
  shuffled-forecast control. The gap is the anticipation the motion carries.
- Drop-aligned motion statistics (speed, stiffness, pose distance from the
  track's running mean): does the full body change earlier than the
  reactive one?
- Renderings, judged by eye.

## Implementation notes

Code: `src/jammer/body.py` (physics, controller, streaming), `bodydata.py`
(tracks, window sampler), `train_body.py`, `eval_body.py`
(`retrieval | drops | rollout | plot`), `tests/test_body.py`.

**Constants.** Unit mass. Natural frequency at mid stiffness: limbs 0–12
log-spaced 0.8–2.8 Hz, expressive 13–15 at 0.7, 1.0, 1.4 Hz. Stiffness
scales `k` by 0.5–2× (so 0.5–4 Hz overall), damping ratio 0.25–1.0
(`c = 2ζ√k`); both follow the slow pathway's sigmoid targets through a 1 s
leaky integrator and start at mid-range. Gain `g_i = 0.75 k_mid,i`: static
deflection for `u = 1` is 0.75 at mid stiffness (0.375–1.5 over the range).
Worst-case bang-bang control (`u = sign(q̇)`, softest, least damped) settles
near |q| = 4; trained motion stays within about ±1.7. Controller: slow GRU
(64) at 5 Hz → stiffness/damping targets; fast GRU (128) at 50 Hz on
[lagged fast features, slow GRU state, q, 0.1 q̇] → `u`. 122k parameters
with the stand-in slow features, 179k with the 370-dim export.

**Timing.** `fast[t]` is used at frame `t + 6`. `slow[j]` is taken to
summarise audio up to the end of 5 Hz step `j` and is used during step
`j + 1`. Sequences always start from rest with zero inputs before the
start. Window starts lie on the 0.2 s grid.

**Training defaults.** Batch 64, burn-in 3–5 s (random per batch) + 4 s
observed, Adam 1e-3, gradient clip 1, symmetric InfoNCE with learned
temperatures, observer noise σ = 0.25, effort weight 0.03, loss weights 1/1.
Half of each batch is one track at times ≥ 12 s apart (fewer if the track is
short), the rest from other tracks.

**Deviations and choices.**

- `g` is per coordinate (proportional to `k_mid`), not one scalar, so all
  coordinates have the same amplitude scale. Damping is integrated
  implicitly (`v ← (v + dt(−kq + gu)) / (1 + c dt)`).
- Reactive body (`--no-slow`): the slow pathway is kept but fed 5 Hz block
  means of the lagged fast features, rather than freezing stiffness. Both
  bodies then have the same capacity and actuated channels and differ only
  in information.
- Noise 0.25 / effort 0.03 instead of the first guess 0.1 / 0.1: with the
  latter the motion was smooth but timid (per-coordinate std ≈ 0.1 within a
  window); the new values roughly double it with ~1 % of controls saturated.
- One intra-op thread by default: the per-frame tensors are tiny and more
  threads were slower. About 1.5–2 steps/s per process on this CPU.
- `load_export_track` is written against the agreed shapes but the npz key
  names (`EXPORT_KEYS`) and the row-stamping of the 5 Hz arrays are
  assumptions to check against the first real file.
- Retrieval at test time excludes same-track candidates closer than 12 s
  (their audio overlaps the target).

**Smoke run** (5 training tracks, held-out `blokone_the_storm`, 14 min /
~1,300 steps each, 155 test windows, chance top-1 0.007). Far too little
data for conclusions; both bodies memorise the training tracks (train
*next* accuracy → 1.0, test *next* InfoNCE above the chance value).

| body | now top-1 / top-5 | next top-1 / top-5 |
|---|---|---|
| full | 0.95 / 1.00 | 0.24 / 0.40 |
| reactive | 0.96 / 1.00 | 0.19 / 0.45 |
| full, slow features shifted half a track at test | 0.85 / 0.97 | 0.15 / 0.28 |

No full-vs-reactive gap is resolvable (standard error ≈ 0.03 on one track),
and the stand-in slow features are only long-window acoustics, so none was
expected. Whole-track rollouts score the same as 4 s burn-ins, so the
controller does not drift over minutes. Over half of the motion's power is
below 0.2 Hz: much of the identification is carried by slowly drifting
posture rather than by movement.
