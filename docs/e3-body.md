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
