# E3 results — the body, trained on the corpus

Design: `e3-body.md`. Forecast inputs: `e1-e2-results.md`. Data: 1,695
training tracks, evaluated on the 154-track unseen-artist test split (209
labelled drops). Four bodies, 8 CPU-hours each (19–24k steps): slow inputs
from the long-context forecaster (`long`, two seeds), from the short-context
acoustic forecaster (`short`), and none (`none`, the reactive body).

## Headline

**The body dances and is tightly synchronised, but its motion carries no
anticipation beyond what a reactive body carries.** The tightened success
test in `beliefs.md` is not met.

## Does the motion identify the upcoming music?

"next" retrieval from 4 s of motion (top-1; whole-track rollouts; chance
about 0.01 same-track, 0.06 matched):

| body | same-track | present-matched |
|---|---|---|
| long, seed 0 | 0.408 | 0.555 |
| long, seed 1 | 0.383 | 0.529 |
| short | 0.418 | 0.553 |
| none (reactive) | 0.445 | 0.573 |

The two `long` seeds differ by 0.025–0.03, as much as any difference between
variants; the reactive body is nominally best. Shifting the slow input by
half a track costs `long` 0.04–0.07, so the forecasts are used — for
information the reactive body obtains from the audio anyway. "now" retrieval
is 0.90–0.93 for all.

## Sync and dynamics (mean over test tracks)

| | long s0 | long s1 | none | short |
|---|---|---|---|---|
| accent lag (s) | 0.02 | 0.02 | 0.02 | 0.02 |
| accent–onset correlation peak | 0.85 | 0.85 | 0.87 | 0.87 |
| motion energy, 4 s after / before drops | 1.34 | 1.54 | 1.42 | 1.42 |
| loudness correlation | 0.50 | 0.41 | 0.46 | 0.46 |
| share of motion power below 0.2 Hz | 0.42 | 0.45 | 0.34 | 0.39 |

The direct accent term fixed the lag and weak sync a blind critique found in
the first learned motion (0.2–0.5 s, correlation ~0.2). Beat-frequency share
of motion power is low (0.03–0.05 against 0.09 for the onsets themselves):
accents are on time, but there is little sustained pulse.

## Before drops

Limb speed relative to the −20…−8 s baseline falls to 0.86–0.88 in the last
second before a drop in all four bodies and recovers to 1.08–1.14 after it.
`long` does not differ from `none` or `short`; learned stiffness is flat
through the drop. See `img/e3_drop_aligned_full.png`.

## What is visible

The renderer's tension channel is driven directly by the long forecaster's
P(drop within 8 s) (causal, corpus-level scaling, no labels). On test tracks
it rises several seconds before drops and collapses about a second after
them, with false alarms (elevated roughly 10 % of the time on the example
track). `img/e3_lunacy_drop64.png` shows a test-track drop at 10 fps: the
figure gathers and warms before the drop, releases after it. Per E1/E2 that
anticipation is acoustic (the audible build), not knowledge of form.

## Reading

- What worked: differentiable body + contrastive objective + accent term
  gives varied, weighted, on-time motion from a 180k-parameter causal
  controller, without rewards for specific moves and without RL.
- What did not: every route to *form-level* anticipation (pretrained LM
  state, minutes of context, oracle bar grid, forecast-fed body) shows no
  margin over causal acoustics at drops or on repeated sections.
- Doubts: 1,700 tracks may be too few to learn form; the forecast targets
  are coarse band energies; the "next" objective is satisfiable from the
  present; only one pretrained model (MusicGen-small, 30 s context) was
  tried.
