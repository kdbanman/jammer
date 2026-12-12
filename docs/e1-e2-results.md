# E1 + E2 results — does the LM state, or minutes of context, know what is coming?

**Verdict.** On 154 unseen-artist test tracks: the frozen LM state forecasts
the music's change better than causal acoustic summaries (**E1 passes**, R²
+0.031, mostly in the next few seconds), and minutes of context add a smaller
gain that grows with horizon (**E2 passes weakly**, R² +0.013, +0.031 at
16–32 s). **Neither helps with drops**: every model's drop probability is
about as good as the acoustic baseline's, rises at the same moment, and does
not tell a build that resolves from one that does not. No sign of
repetition-aware forecasting. The thesis ("the visual changes before the
drop for a reason a riser detector does not have") is not supported yet.

## Setup

- **Corpus** (`docs/corpus.md`): 2,000 Jamendo dance tracks, split by artist
  1,695 / 151 / 154; six E0 tracks as a `case` split. 163 h.
- **Features** (`cloud/features.py`): `facebook/musicgen-small`, window 1500,
  hop 500 as in E0, decoder in fp16, 16 windows per batch. Check against the
  E0 CPU code on 150 s of audio: identical tokens, mean |Δnll| 0.007 (max
  0.25 on single frames, 0.026 after 5 Hz pooling), hidden states within
  0.5 %. 44× real time per T4; 3.7 GPU-hours for everything.
- **5 Hz pooling and availability** (`src/jammer/pooled.py`): step *s* is the
  mean over frames [10s, 10s+10). Every feature of step *s* counts as
  available one step later. A forecast at step *t* (time (t+1)/5 s) reads
  steps ≤ t−1 only. `tests/test_forecast.py` perturbs features from step *s*
  on and checks that outputs at steps ≤ s are unchanged (and that step s+1
  changes) for all four models, through the sliding-window inference.
- **Task** (`src/jammer/forecast.py`): descriptor d = 8 coarse log-mel bands +
  flux, z-scored on train. Target for each window (0,1], (1,2], (2,4], (4,8],
  (8,16], (16,32] s = mean of d over the window − mean of d over the last 2 s
  *available* (steps t−10…t−1), so "predict zero" is a causal persistence
  forecast. Heads: Gaussian mean and log-variance per target, one drop logit
  per window. Windows past the track end are masked.
- **Labels** (`src/jammer/labels.py`, never inputs). Drops: the E0 low-band
  jump detector with a lower threshold (8 dB) but requiring ≥ 60 % of the 8 s
  before to be ≥ 8 dB under the track's full level and ≥ 60 % of the 8 s after
  to be within 4 dB of it; tuned on rendered curves of 18 tracks. It no
  longer fires on one-bar fills and catches softer entries; it still misses
  entries in tracks with a sparse kick. **2,873 drops in 1,475 of 2,006
  tracks** (test: 209 in 108). Causal build detector: bass out for the whole
  last second (≥ 8 dB under the best 4 s level of the past minute) and upper
  bands +2 dB or flux +25 % against 6–8 s earlier. It fires 3.3 % of the
  time in **5,260 segments**; 1,339 are followed by a drop within 8 s and 55 %
  of drops have it firing in their last 8 s. Repeat pairs: two 16 s spans
  with mean texture similarity ≥ 0.75 whose next 8 s have similarity ≤ 0.25:
  1,647 pairs (test: 133 in 79 tracks).

### Models

All four share targets, heads, splits and two elapsed-time inputs.

| | inputs | network | params (trained) |
|---|---|---|---|
| **A-short** | 69 acoustic features (64 mel, rms, low band, flux mean/max, centroid): current value and mean / std / slope over the past 1, 4, 16 s | MLP 2×512 | 0.68 M |
| **L-short** | the same + LM hidden states of layers 12 and 24 (current and 4 s mean, projected 4096→128) + the same summaries of nll / entropy | MLP 2×512 | 1.31 M |
| **A-long** | A-short's inputs and state | frozen A-short + causal transformer (6 layers, d 256, 4 heads, rotary positions, ≤ 1024 steps = 205 s) whose output is added to A-short's outputs through a zero-initialised layer | 5.1 M |
| **L-long** | L-short's inputs and state | the same on frozen L-short | 5.1 M |

Why the long models are built this way: a transformer trained from scratch
memorised the 1,695 training tracks (train loss 0.11 against val ≈ 1.0 by
epoch 42 of the first attempt). The residual form starts exactly at its
short model, so whatever it gains on held-out tracks comes from context.
Inference slides a 1024-step window with hop 128 (each step sees 897–1024
steps, or everything since the start).

Training: AdamW, one-cycle schedule, one random 1024-step crop per track per
epoch, checkpoint with the best val loss. Schedule lengths chosen on val
with seed 0 (A-short 48 epochs, L-short 16, long 8); three seeds each.
Val loss (Gaussian NLL + BCE): A-short 0.489–0.496, L-short 0.406–0.410,
A-long 0.477–0.482, L-long 0.395–0.408.

## Results (test split, mean of 3 seeds, 95 % bootstrap CI over tracks)

![scores](img/e1e2_scores.png)

### 1. Forecast accuracy: R² against predicting no change

| model | (0,1] | (1,2] | (2,4] | (4,8] | (8,16] | (16,32] | mean |
|---|---|---|---|---|---|---|---|
| A-short | 0.241 | 0.189 | 0.188 | 0.198 | 0.282 | 0.396 | 0.249 [0.235, 0.261] |
| L-short | 0.295 | 0.230 | 0.224 | 0.225 | 0.297 | 0.408 | 0.280 [0.264, 0.293] |
| A-long | 0.243 | 0.194 | 0.196 | 0.212 | 0.303 | 0.428 | 0.262 [0.247, 0.277] |
| L-long | 0.304 | 0.240 | 0.237 | 0.242 | 0.317 | 0.430 | 0.295 [0.279, 0.309] |

| paired difference | (0,1] | (4,8] | (16,32] | mean |
|---|---|---|---|---|
| **E1** L-short − A-short | +0.054 [0.048, 0.062] | +0.027 [0.018, 0.035] | +0.011 [−0.000, 0.020] | **+0.031 [0.025, 0.036]** |
| **E2** A-long − A-short | +0.002 [0.002, 0.003] | +0.014 [0.009, 0.018] | +0.031 [0.020, 0.042] | **+0.013 [0.009, 0.017]** |
| L-long − A-long | +0.061 [0.054, 0.068] | +0.030 [0.022, 0.038] | +0.002 [−0.008, 0.012] | +0.032 [0.027, 0.038] |
| L-long − A-short | +0.063 [0.056, 0.071] | +0.044 [0.035, 0.052] | +0.034 [0.017, 0.049] | +0.046 [0.039, 0.053] |

Seed-to-seed sd of the mean R² is ≤ 0.0024. The LM's advantage is largest for
the next second and gone by 16–32 s; the context advantage is the mirror
image. They add up. R² rising again at long horizons is regression to the
track's mean (the last 2 s are a noisy reference), not foresight.

### 2. Drop forecasting: "a drop onset falls in this window"

| AUROC | (0,1] | (1,2] | (2,4] | (4,8] | (8,16] | (16,32] |
|---|---|---|---|---|---|---|
| A-short | 0.887 | 0.882 | 0.876 | 0.835 | 0.736 | 0.632 |
| L-short | 0.896 | 0.885 | 0.879 | 0.837 | 0.748 | 0.649 |
| A-long | 0.891 | 0.886 | 0.880 | 0.839 | 0.743 | 0.640 |
| L-long | 0.909 | 0.903 | 0.891 | 0.848 | 0.756 | 0.657 |
| L-long − A-short | +0.022 [0.009, 0.037] | +0.021 [0.010, 0.033] | +0.015 [0.005, 0.025] | +0.013 [0.001, 0.025] | +0.019 [0.005, 0.035] | +0.024 [0.004, 0.045] |

| average precision | (0,1] | (1,2] | (2,4] | (4,8] | (8,16] | (16,32] |
|---|---|---|---|---|---|---|
| base rate | 0.005 | 0.005 | 0.010 | 0.020 | 0.039 | 0.076 |
| A-short | 0.046 | 0.040 | 0.071 | 0.100 | 0.105 | 0.130 |
| L-short | 0.074 | 0.040 | 0.068 | 0.102 | 0.117 | 0.134 |
| A-long | 0.046 | 0.040 | 0.069 | 0.096 | 0.107 | 0.135 |
| L-long | 0.097 | 0.057 | 0.082 | 0.109 | 0.121 | 0.140 |

CIs are ±0.02–0.03 on AUROC and wide on AP (`out/e1e2/report.md` has all of
them). L-short − A-short and A-long − A-short are within noise or tiny
(A-long: +0.004 AUROC everywhere). Only L-long is consistently above the
baseline, by 0.01–0.02 AUROC; its AP gain is in the last second before the
onset (0.097 vs 0.046), which is too late to call anticipation. All models
are far above chance, but precision is low: they know "a drop is plausible
around now", not when.

### 3. Conditional on the build detector (the "builds are audible" control)

| | A-short | L-short | A-long | L-long | L-long − A-short |
|---|---|---|---|---|---|
| steps with the detector firing (6,225; 18 % followed by a drop within 8 s): AUROC | 0.670 | 0.678 | 0.657 | 0.691 | +0.021 [−0.033, 0.073] |
| last build before a drop (82) vs builds with no drop within 8 s (274), score = mean P over the build's last 2 s: AUROC | 0.752 | 0.743 | 0.736 | 0.756 | +0.003 [−0.055, 0.062] |
| same, AP | 0.471 | 0.454 | 0.440 | 0.517 | +0.046 [−0.043, 0.127] |

Once we restrict to moments that already sound like a build, every model is
much weaker (0.67 against 0.84–0.89 unconditionally) and **no model beats
the acoustic baseline**. Telling a real build from a fake one is done at
AUROC ≈ 0.75 by acoustics alone; neither the LM state nor context improves
it. This is the tightened success test, and it is null.

### 4. Drop-aligned outputs

![drop-aligned](img/e1e2_drop_aligned.png)

Mean P(drop in 4–8 s) over 209 test drops: 0.046 at −20 s for every model,
then 0.058 / 0.060 / 0.057 / 0.060 at −12 s, 0.074 / 0.078 / 0.071 / 0.080 at
−8 s and 0.093 / 0.094 / 0.088 / 0.098 at −4 s (A-short / L-short / A-long /
L-long; sem ≈ 0.005). All four leave the baseline together at about −14 s,
which is when breakdowns typically start, and only double. **L-long does not
rise earlier than A-short.** It is a little sharper in the last 4 s
(P(drop in 2–4 s) at −2 s: 0.073 vs 0.060). Predicted change and predicted
log-variance creep up through the breakdown and jump *at* the drop: the
same react-then-adapt shape E0 found. The LM models are more confident
(lower log-variance) in steady sections.

Case tracks (not in the test numbers): the models raise P(drop within 8 s) to
0.2–0.4 for the length of a breakdown, i.e. they report the state "bass is
out", and let it decay before the drop at 141 s of The Storm.

![the storm](img/e1e2_case_blokone_the_storm.png)
![scorpion](img/e1e2_case_redmann_scorpion.png)

### 5. Repetition: same section, different continuation

133 pairs in 79 test tracks; forecasts made in the last 2 s of each 16 s
span, windows up to 8 s ahead.

| | A-short | L-short | A-long | L-long |
|---|---|---|---|---|
| R², first occurrence | 0.180 | 0.248 | 0.212 | 0.276 |
| R², second occurrence | 0.181 | 0.231 | 0.206 | 0.255 |
| second − first | +0.001 [−0.079, 0.066] | −0.017 [−0.096, 0.053] | −0.006 [−0.086, 0.057] | −0.022 [−0.102, 0.049] |
| rms difference between the two forecasts (true: 0.98) | 0.188 | 0.232 | 0.196 | 0.250 |
| cosine of forecast difference with true difference | 0.318 | 0.391 | 0.308 | 0.398 |

No model forecasts the second occurrence better than the first. The long
models' forecasts differ between occurrences barely more than the short
ones' (A-long − A-short: +0.007 rms) and not more usefully (cosine −0.010
[−0.028, 0.004]). The LM models' forecasts do differ more and in the right
direction (+0.073 [0.029, 0.111] cosine for L-short − A-short), but L-short
has no memory: that is the LM state hearing differences between the two
"similar" spans that the pair finder and the acoustic summaries miss, not
"knowing a breakdown follows the third chorus". With 79 tracks the CIs on
the R² change are ±0.07, so a modest effect could hide; nothing points to one.

## What passed, what is null, what is doubtful

**Passed.** The frozen MusicGen state carries information about the next
0–8 s that our acoustic summaries lack (E1), robust across seeds and windows.
Minutes of context help forecasts 8–32 s ahead (E2), a small effect. Both
survive the availability shift and an artist-disjoint test set.

**Null.** Everything about drops specifically. Unconditional drop AUROC
gains are ≤ 0.02 and appear only when LM state and context are combined;
given an audible build there is no gain at all; fake vs real builds are not
separated better; drop-aligned curves show no earlier rise; no
repetition-aware behaviour. Where E0 said the LM signals mirror the build,
E1/E2 say the same of trained forecasts: they encode "we are in a
breakdown", which acoustics already give.

**Doubtful.**
- The E1 gain is concentrated in the next second. Part of it may be finer
  knowledge of the present (beat phase, exact timbre) rather than of the
  future; a stronger acoustic baseline (raw 50 Hz mel context) might close
  some of it. It is not evidence of structural anticipation.
- The long models can only *add* to a frozen short model, were trained for
  8 epochs on 1,695 tracks and overfit after 3–5. A null from them is a null
  for this corpus size, not for long context in general.
- Drop labels come from a low-band detector; "drop within 8 s after a build"
  is defined by two of our own heuristics. The repeat-pair finder uses
  1 s texture statistics and surely admits pairs a listener would not call
  the same section. Jamendo dance is amateur-heavy; 26 % of tracks have no
  detected drop.
- Elapsed time is an input to all models, so some of the drop skill is
  "intros end around 30–60 s". That is fair for a visualiser but is not
  musical understanding.
- Two bugs of ours were found and fixed before any number here was
  produced: a hidden-state pack left 88 % empty by two overlapping jobs (it
  made the LM features look useless), and a misaligned final window in the
  sliding inference (now tested). `cloud/train.py::check` verifies the pack.

## Cost and reproduction

Modal spend for everything (fetch, features, labels, all training including
the discarded attempts, evaluation, export): **about $11** of the $15 cap
(Stage 5 below added about $1.5, under a cap raised to $18).
Features ≈ $3.3; the twelve final training runs ≈ $1; roughly $3.5 went into
the first, overfitting training attempt and the sweeps.

Exports for downstream work are on the volume under `export/` (per-track
5 Hz npz with forecasts of L-long seed 0 and A-short seed 1, labels, index,
checkpoints, a 50 Hz array per track in its own shards, tar shards with
sha256 in `manifest.json`; layout in
`export/README.md`, written by `cloud/export.py`). A token-guarded,
scale-to-zero endpoint serves them with HTTP range support; its URL and
token are not in the repo.

```sh
pip install 'modal[api-proxy-support]'
PYTHONPATH=src modal run --detach cloud/corpus.py::main --meta $M   # docs/corpus.md
modal run --detach cloud/features.py::main
modal run cloud/labels.py::main
modal run cloud/train.py::pack && modal run cloud/train.py::check
modal run --detach cloud/train.py::main --models A-short,L-short
modal run --detach cloud/train.py::main --models A-long,L-long
modal run cloud/evaluate.py                     # out/e1e2/results.json, docs/img/e1e2_*.png
PYTHONPATH=src python -m jammer.report out/e1e2/results.json
modal run cloud/export.py && modal run cloud/export.py::fast && modal deploy cloud/export.py
# Stage 5
modal run --detach cloud/grid.py::main && modal run cloud/train.py::grid
modal run --detach cloud/train.py::main --models A-short+grid,L-short+grid
modal run --detach cloud/train.py::main --models A-long+grid,L-long+grid
modal run cloud/evaluate.py::grid
```

## Stage 5 — is the missing ingredient metrical time? (oracle test)

**Verdict: mostly no.** Drops in this corpus do sit on the bar grid, so the
hypothesis is alive as a fact about the music. But handing the models an
*oracle* beat / bar / phrase position changes almost nothing: forecast R²
and drop detection are unchanged, the build-conditional test stays null,
and only the timing of predicted drop mass sharpens slightly (expected
timing error −0.2 to −0.3 s out of about 10 s).

**Grid** (`cloud/grid.py`, `src/jammer/grid.py`). Beats and downbeats from
`beat_this` (final0 checkpoint, no DBN) on the whole track, i.e. non-causal;
250× real time on a T4. Beats are numbered on a steady grid (period refined
by regression, so beatless breakdowns do not lose count). A grid is *clean*
if ≥ 90 % of beat intervals are within 10 % of a whole number of periods,
≥ 90 % of downbeats share one phase modulo 4 beats, and beats span ≥ 80 % of
the track. **584 of 2,006 tracks (29 %) are clean** (train 492, val 40,
test 51, case 1). Tempo is rarely the problem (median stability 0.98); the
downbeat phase is (median agreement 0.68): the tracker, or the music,
changes its mind about where "one" is in most of these tracks.

**Data fact, no model** (786 drops in the clean tracks, all splits):

| drop onset lands… | observed | chance |
|---|---|---|
| within 1/8 bar of a downbeat | 65 % | 25 % |
| on a multiple of 4 / 8 / 16 / 32 bars from the first downbeat | 54 / 34 / 17 / 8 % | 25 / 12.5 / 6.3 / 3.1 % |
| a multiple of 4 / 8 / 16 / 32 bars after the previous drop (368 gaps) | 61 / 45 / 24 / 12 % | same |

Bars modulo 8 from the first downbeat: 266, 76, 83, 53, 160, 35, 39, 74 drops
at 0…7. So phrase position carries real information (about 2.7× chance at 8
bars, 3.6× relative to the previous drop), but two thirds of drops are *not*
on an 8-bar boundary of our grid, which bounds what any phrase counter can do
here. Some of that is detector timing and grid error.

**Models.** 19 extra inputs per step: tempo; sin/cos of beat phase, bar
phase and bars-since-first-downbeat modulo 8, 16, 32; sin/cos of
bars-since-the-last-large-change modulo 8, 16, 32 (change = causal event:
the 2 s low-band mean moves ≥ 8 dB against the 8 s before; usable one step
after detection) and that count itself; a clean flag. All zero for tracks
without a clean grid. A-short+grid, L-short+grid and the long models on top
of them were trained exactly like their counterparts (all tracks, same
seeds). Val loss over all tracks improves by about 0.004 for each.

Results on the **51 clean-grid test tracks** (68 drops in 33 tracks), grid
minus no-grid, 95 % CI over tracks:

| | A-short | L-long |
|---|---|---|
| mean R² (0.243 / 0.298 without grid) | +0.000 [−0.004, 0.004] | −0.003 [−0.006, 0.002] |
| drop AUROC, (0,1] | −0.001 [−0.010, 0.008] | −0.002 [−0.007, 0.003] |
| drop AUROC, (4,8] | +0.007 [−0.001, 0.016] | −0.004 [−0.013, 0.004] |
| drop AUROC, (8,16] | +0.014 [0.002, 0.025] | −0.001 [−0.010, 0.008] |
| build firing → drop within 8 s, AUROC (1,989 steps) | −0.014 [−0.048, 0.024] | +0.007 [−0.012, 0.025] |
| last build before a drop (25) vs unresolved (84), AUROC | +0.009 [−0.025, 0.046] | −0.011 [−0.037, 0.016] |
| timing: log q(true window), 2,524 steps in the 8 s before drops | +0.056 [0.026, 0.083] | +0.034 [0.005, 0.067] |
| timing: expected absolute error (s) | −0.27 [−0.38, −0.14] | −0.19 [−0.33, −0.08] |
| repetition (35 pairs): R² second − first occurrence | −0.020 [−0.035, −0.004] | −0.009 [−0.037, 0.024] |

Timing sharpness: q is the six per-window drop probabilities normalised to
sum to one. Absolute levels: log q(true window) is −2.61 for a prior
proportional to window length, −2.29 / −2.23 for A-short without / with
grid, −2.33 / −2.29 for L-long; expected absolute error 12.7 s for the
prior, 10.4 / 10.1 s and 10.7 / 10.5 s. In other words, in the last 8 s
before a drop every model still puts most of its drop mass on the 8–32 s
windows, and the grid moves that by a few percent. AP differences are
within noise, with small losses in the (0,1] window for the LM models
(L-long −0.014 [−0.030, −0.002]). L-short and A-long behave like A-short
(`out/e1e2/report_grid.md` after `modal run cloud/evaluate.py::grid`).

**Reading.** Knowing the bar and phrase position is not what stops these
models from anticipating drops. The one consistent gain, a slightly sharper
"when", is real but tiny, and it appears with or without LM state or long
context. Caveats: only 492 training tracks carry grid inputs; the test set
is 51 tracks and 68 drops; phrase position is counted from the first
downbeat and from causal low-band changes, which may not be the phrase
origin a listener uses; `beat_this` ran without its DBN. The grid inputs
were not added to the exports.
