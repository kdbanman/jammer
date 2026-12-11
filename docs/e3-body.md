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

- *Observer is blind to static pose*: each coordinate's window mean is
  removed after the noise is added (`--no-demean` restores raw q;
  `--observe-velocity` gives it 25 Hz differences only).
- *"next" target is the change* (`--next-target delta`): the upcoming 8 s
  descriptor minus the mean descriptor of the observed 4 s.
- *Present-matched negatives* (`--match-frac 0.5`, `--match-group 4`): half
  the batch is groups of an anchor window plus its nearest neighbours by
  "now" summary (mean and std over the 4 s of each descriptor dimension,
  standardised), same track, ≥ 12 s from the anchor and from each other
  (table of 8 per 1 s grid point, built in `prepare`; other tracks fill a
  group if the track runs out). The other half is as before (half one
  track ≥ 12 s apart, half other tracks). Same-track pairs closer than 12 s
  that end up in one batch are masked out of the loss.
- *References without a body* (`--reference full|fast`): the same heads on
  the controller's lagged inputs over burn-in + window (ceiling) or on the
  lagged fast features of the observed window (reactive floor).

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
~1,300 steps each, 155 test windows, whole-track rollouts). Far too little
data for conclusions: everything memorises the training tracks (train
accuracies → 1.0, test *next* InfoNCE above its chance value). "matched" =
candidates restricted to the 16 present-matched windows (chance top-1
0.059, top-5 0.29); "same" = all same-track windows ≥ 12 s away (chance
0.007).

| | now top-1 (same) | next top-1 / top-5 (same) | next top-1 / top-5 (matched) |
|---|---|---|---|
| full body | 0.99 | 0.17 / 0.35 | 0.37 / 0.79 |
| reactive body | 0.98 | 0.19 / 0.37 | 0.40 / 0.79 |
| full body, slow shifted half a track at test | 0.98 | 0.14 / 0.32 | 0.32 / 0.75 |
| reference: fast features of the window (floor) | 0.96 | 0.22 / 0.50 | 0.36 / 0.84 |
| reference: all controller inputs (ceiling) | 0.83 | 0.07 / 0.27 | 0.28 / 0.61 |

Reading: no anticipation is resolvable (standard error ≈ 0.04). The
"ceiling" is *below* the floor here: with five tracks, the 84-channel, 8 s
reference overfits more than the 12-channel one, so the bounds only become
meaningful on the corpus. The floor is far above chance on matched
candidates: matching on mean/std leaves the temporal detail of the 4 s
window, which still predicts the change, so matched accuracy must be read
against the floor, not against chance. Rollouts score the same as 4 s
burn-ins (no drift over minutes).

Motion before → after making the observer pose-blind (full body; share of
power per band, all coordinates pooled):

| trajectory | <0.2 Hz | 0.2–1 Hz | 1–4 Hz | >4 Hz | std within 4 s |
|---|---|---|---|---|---|
| the_storm, raw observer | 0.73 | 0.16 | 0.11 | 0.002 | 0.20 |
| the_storm, de-meaned observer | 0.57 | 0.21 | 0.22 | 0.002 | 0.30 |
| voyage_to_pluto, raw observer | 0.56 | 0.22 | 0.22 | 0.002 | 0.18 |
| voyage_to_pluto, de-meaned observer | 0.49 | 0.23 | 0.29 | 0.002 | 0.21 |

The body neither went limp nor jittery, so noise and effort were left
alone (3–5 % of controls saturated). Posture still drifts — about half the
power is below 0.2 Hz — but now as an unpenalised by-product the observer
cannot use; |q| reaches 2.2 on the held-out track, beyond the nominal ±1.5.

### Round 3: level-priced effort, sync head, sync metrics

- **Level-priced effort** (`--effort-alpha 0.7`, 0 = flat): the effort term
  is `effort · mean(exp(−α·level(t)) · u²)`. `level` (`bodydata.causal_level`)
  is loudness + low band (standardised), 1 s trailing mean, z-scored against
  the mean/std of the track so far (10 s prior of mean 0), clipped to ±2. It
  is used only in the loss; the controller has to infer it.
- **Sync head** (`--w-sync 1`, 0 = off; `train_body.sync_loss`): memoryless
  per-frame observer at 50 Hz on (q_t − window mean, 0.2 q̇_t) + noise,
  against a per-frame music embedding (5-frame causal conv ending at
  t − 6 frames); window score = mean per-frame cosine; negatives = other
  windows in the batch and the window's own music shifted by ±0.04, ±0.06,
  ±0.1 … ±0.6 s. *Deviation:* this observer is given the body's true
  velocity (plus noise); finite differences of q at σ = 0.25 are almost all
  noise. The two finest shifts were added after a first run with only
  ±0.1 … ±0.6 s.
- **`audio_lag_s = 0.12`** is written into rolled-out trajectory files.
- Natural frequencies were left as they were.
- **`eval_body sync`** (`sync_metrics`): lag and height of the peak
  cross-correlation between limb-speed accent and onset accent (each minus
  its centred 0.5 s mean; of near-equal peaks one beat apart the one
  nearest 0 is reported; the 0.12 s availability lag is not subtracted);
  motion energy 4 s after / before drops; share of limb-speed power within
  ±5 % of the beat frequency, half and double; correlation of 2 s-smoothed
  motion energy with loudness.

Smoke rerun (same split and budget, ~1,200 steps). Two runs of each body
are shown where they exist (run A: shifts ±0.1 … ±0.6 s; run B: final
defaults) because they differ by as much as the rounds do.

| trajectory | lag (s) | xcorr peak | energy after/before drop | beat share (onsets: 0.26 / 0.39) | corr with loudness |
|---|---|---|---|---|---|
| the_storm, round 1 | +0.20 | 0.15 | 1.48 | 0.13 | 0.72 |
| the_storm, round 2 | +0.20 | 0.14 | 1.11 | 0.13 | 0.56 |
| the_storm, round 3 full A / B | +0.18 / +0.18 | 0.15 / 0.15 | 1.48 / 1.17 | 0.10 / 0.10 | 0.73 / 0.58 |
| the_storm, round 3 reactive A / B | +0.20 / −0.14 | 0.20 / 0.14 | 1.30 / 1.30 | 0.12 / 0.09 | 0.68 / 0.76 |
| voyage_to_pluto, round 2 | +0.14 | 0.25 | 1.23 | 0.28 | 0.20 |
| voyage_to_pluto, round 3 full A / B | +0.32 / +0.48 | 0.25 / 0.24 | 1.14 / 1.20 | 0.24 / 0.26 | 0.26 / 0.22 |
| voyage_to_pluto, round 3 reactive A / B | +0.12 / −0.24 | 0.24 / 0.25 | 0.58 / 0.60 | 0.30 / 0.27 | 0.07 / 0.07 |

Reading, honestly: neither new term has a measurable effect yet.

- The sync loss is solved almost immediately (≈ 0.002, every window beats
  all its shifted copies by step ~125) and then gives no gradient. A score
  summed over 200 frames only needs *some* component of the motion to
  follow the fast features; it does not force speed accents onto onsets.
  The accent cross-correlation stays low and broad (0.14–0.25), which is
  also why the lag estimate jumps between runs; beat share did not rise
  (slightly lower on the_storm).
- These metrics do not reproduce the two faults measured on the video for
  round 2 (energy falling ×0.79 across the drop, accents 0.5 s late): here
  round 2 gives 1.11 over the track's three drops and +0.20 s (0.08 s
  beyond the availability lag). The video measures the rendered figure, and
  the cross-correlation peak is weak enough that a beat-period alias
  (0.34 s at 176 bpm) is plausible in either measurement.
- Level pricing: drop energy ratio and loudness correlation went up in run
  A and not in run B.
- Degraded: more control effort (mean u² 0.31 → 0.38–0.43, saturated
  controls 3–5 % → 8–13 %), power above 4 Hz 0.2 % → 0.4–0.7 %, |q| up to
  2.3–2.5.

Retrieval, whole-track rollouts, next top-1 / top-5 (run B; run A in
brackets where different in kind): full 0.19 / 0.41 same-track, 0.40 / 0.79
matched (A: 0.44 / 0.81); reactive 0.23 / 0.52 same-track, 0.54 / 0.82
matched (A: 0.45 / 0.81); *now* top-1 0.98 / 0.96. Still no anticipation
gap. Spectrum (full B; <0.2, 0.2–1, 1–4, >4 Hz; std within 4 s): the_storm
0.53 / 0.25 / 0.22 / 0.004, 0.33; voyage_to_pluto 0.44 / 0.29 / 0.27 /
0.007, 0.26.
