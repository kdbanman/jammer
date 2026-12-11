# E0 results — do the signals exist?

**Verdict: pass on "structured, not noise"; no anticipation.** Surprise and
entropy are structured at beat, phrase and section timescales, but around
drops they are *change detectors with a ~4 s decay*, not predictors. What
rises before a drop is mostly explained by the audible build.

## What was run

`facebook/musicgen-small` (EnCodec 32 kHz, 50 Hz × 4 codebooks), frozen, null
text conditioning, 4 CPU threads. `jammer.extract` teacher-forces real tokens
through the delay pattern in 1500-frame windows, hop 500 (≥ 20 s context after
the first 30 s) and saves `nll[T,4]`, `entropy[T,4]`, hidden layers 12 and 24,
and causal acoustic features. Six CC tracks (`docs/e0-tracks.md`, 37 min);
`jammer.plot_signals` per track, `jammer.drop_aligned` across tracks. Drops are
found *non-causally* (≥ 10 dB jump of the 4 s-mean low-band level, up to the
track's typical level) and used for analysis only: 18 drops.

Causality: `hidden[t]` has seen frames < t. `nll[t,k]` scores frame t given
frames < t plus, via the delay pattern, coarser codebooks up to frame t+k−1
(≤ 40 ms). EnCodec's encoder sees 3.73 frames (75 ms) of future audio. Total
fixed latency ≤ 120 ms; nothing else looks ahead.

| track | audio | encode | LM | total | drops found (s) |
|---|---|---|---|---|---|
| bandulu_living_death | 281 s | 31 s | 83 s | 119 s | 41.4, 85.4, 106.7, 190.7, 213.4, 266.7 |
| blokone_ghosts | 426 s | 44 s | 128 s | 179 s | 98.1, 305.4 |
| blokone_the_storm | 327 s | 37 s | 95 s | 139 s | 54.6, 141.0, 271.9 |
| cubicle_there_are_days | 485 s | 52 s | 154 s | 214 s | 170.7, 335.0 |
| prism_voyage_to_pluto | 288 s | 30 s | 87 s | 123 s | 21.5, 66.0, 197.7 |
| redmann_scorpion | 419 s | 44 s | 124 s | 174 s | 28.2, 260.1 |

About 0.42× real time end to end (3.3 s per 30 s LM window).

## Sanity checks (`pytest -s tests/`)

- Causality: replacing audio after frame T with noise changes nothing before
  T − latency (max |Δ| = 0 for nll, entropy, hidden; acoustic features exact).
- Delay/conditioning handling: tokens generated greedily by the library's own
  unconditional `generate` are the argmax of our teacher-forced distributions
  at 100 % of positions in all 4 codebooks; on sampled tokens nll ≈ entropy.
- Surprise, nats/frame summed over codebooks (uniform = 30.5): real music
  **12.95**, same tokens shuffled in time **25.39**, codebooks 2–4 misaligned
  by one frame 18.29.
- White noise scores 12.60 (σ=0.1; 18.2 at σ=0.5, 3.2 at σ=0.01), i.e. *not*
  above music: EnCodec maps it to 5–9 distinct codebook-1 tokens, so codebook
  1 is trivially predictable (0.5 nats) while 2–4 are near-random. Not a bug.

## Observations

![drop-aligned](img/e0_drop_aligned.png)
![the storm](img/e0_blokone_the_storm.png)
![voyage to pluto](img/e0_prism_voyage_to_pluto.png)

1. **Structured, not noise.** Raw surprise is beat-locked (autocorrelation
   0.25–0.49 at one beat or half-bar lag; flux has 0.7–0.9). About half the
   variance survives 0.5 s smoothing and a third survives 4 s: ±5 nat
   excursions line up with section boundaries, fills and breakdowns. Codebook
   1 is cleanest (1 nat in a steady groove, 3–4 at changes).
2. **Entropy ≈ surprise**: r = 0.62–0.79 raw, 0.94–0.98 at 0.5 s.
3. **React, then adapt.** Every abrupt change (drop, breakdown onset, fill)
   gives a jump that decays over ~4–8 s as the new material enters the
   context. A breakdown onset is as surprising as a drop (The Storm, 109 s).
4. **Before drops** (z per track, 0.5 s causal mean, mean ± sem, 18 drops):
   surprise is +0.34 ± 0.25 at −8…−4 s, +0.50 ± 0.26 at −4…−1 s, +0.92 ± 0.29
   in the last second, +0.85 ± 0.27 in the first second after, −0.10 ± 0.14
   by +5…+10 s; entropy within 0.05 of that. But over the same seconds low
   band goes −0.74 → −1.09 and centroid +0.40 → +0.88 (bass cut, riser). The
   LM signals do not lead the acoustic features; they mirror the build.
5. **Residuals** (per-track OLS on RMS dB, flux, low band, centroid at the
   same instant; R² 0.13–0.76; surprise~RMS r = −0.01…+0.62, surprise~flux
   −0.37…+0.14): the pre-drop rise shrinks to +0.29 ± 0.20 (−4…−1 s) and
   +0.46 ± 0.20 (last second), about two sem. The clear residual is *at* the
   drop: +0.70 ± 0.22 in 0…1 s, gone by ~4 s. Reactive. The bump at −10 s is
   the breakdown/fill onset in several tracks, also reactive.
6. **Codebook 1 vs 2–4**: same shape. Codebook 1 is higher through the whole
   pre-drop stretch (+0.5–0.6 vs +0.2–0.4 from −20 s: breakdowns are less
   predictable than grooves); its residual is no earlier than the rest.

## Caveats

18 drops from 6 tracks of two labels, not independent within a track, so the
sem is optimistic. The detector misses soft entries and fires on post-fill
re-entries. The regression is linear and instantaneous. Hidden states are
untested (E1); E0 only says scalar surprise/entropy alone do not anticipate.
