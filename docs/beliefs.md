# Working beliefs and experiment plan

Our own positions, written before the prior-art survey (`prior-art.md`) so we
can tell later which ideas were ours and which we absorbed. Revise freely, but
record revisions in the changelog at the bottom.

## Decisions (settled with Kirby, 2026-12-11)

- **Strictly causal.** The visual at time *t* may depend only on audio up to
  *t*. Lookahead turns anticipation into simply knowing.
- **First success test:** on unseen songs, the visual changes measurably
  *before* a breakdown/drop, not just at it.
  - *Tightened after the survey:* builds are audible, so a reactive riser
    detector passes this too. The headline number is therefore the margin
    over a causal acoustic (mel) baseline, and the hard cases are **fake
    drops** (a build that does not resolve) and **repeated builds** (same
    audio, different continuation).

## Beliefs

1. **Anticipation is the thesis.** What a predictive model offers a visualizer
   that a spectrum cannot is its belief about the future. Everything else
   (timbre, energy, rhythm) a reactive visualizer already has.
2. **The shared space is defined, not discovered.** Music has no referent, so
   "music, dance and visual are expressions of the same object" means they
   carry the same temporal/structural information. The objective we pick
   defines the space.
3. **The dance needs an objective, and a body.** With no objective the
   music → visual map is arbitrary; with a pure reconstruction objective it is
   a learned spectrogram. Our answer: the dance is a small, smooth dynamical
   system (a "body" with inertia and an effort budget), and it is trained so
   that **the motion alone carries information about the music's future**.
   Differentiable dynamics replace the MuJoCo + RL loop of the original idea.
4. **Prediction must be made legible.** A hidden state encodes beliefs about
   the future only implicitly. We drive the body with explicitly predictive
   signals (surprise, uncertainty, multi-horizon forecasts), not raw
   activations alone.
5. **Temporal sensitivity is mostly a timescale hierarchy.** Frame-level
   next-step prediction is dominated by acoustic continuity. Song form lives
   at 10–120 s. We expect to need a slow model on top of a fast one, more than
   we expect to need clever tokenization.
6. **Pretrained first.** General musical familiarity (the "third chorus is
   followed by a breakdown" kind) needs a large corpus. We start from a frozen
   pretrained causal music model and train only small things on top.

## Experiment ladder

Each rung is cheap, has a number attached, and decides whether the next rung
is worth it.

- **E0 — signals exist?** Run a frozen causal music LM over a handful of
  open-licensed tracks with clear builds and drops. Extract per-frame
  surprise, entropy and hidden states. Look at them against the waveform.
  *Pass:* signals are structured at musical timescales, not noise.
- **E1 — does the state know what's coming?** Train small probes from the
  frozen hidden state at *t* to the music's change at *t + h* (h = 1…16 s).
  Baseline: the same probe on causal acoustic features (mel statistics) of
  the same past. *Pass:* the LM state beats the acoustic baseline on held-out
  songs, especially in the seconds before annotated or detected drops.
- **E2 — slow model.** A small causal transformer over pooled LM features
  with minutes of context, trained on an open-licensed corpus (one genre
  first) to forecast at multiple horizons. *Pass:* beats E1 probes at long
  horizons; repetition-aware (third-chorus) behaviour visible in case
  studies.
- **E3 — the body.** A low-dimensional damped dynamical system driven causally
  by E1/E2 signals, trained contrastively so a window of motion identifies
  the true upcoming music among distractors, under an effort budget. Rendered
  in screen space. *Pass:* (a) motion changes before drops; (b) motion
  differs between repetitions of a section; (c) silent clips can be matched
  to their songs above chance; (d) it looks good — judged on renderings.

## Open questions

- Is 20–30 s of LM context enough for any anticipation, or is all of it in E2?
- Which future targets are worth forecasting: energy, onset density, timbre
  embedding, the LM's own future state?
- What should the learned part of rendering be? v1: learned body, fixed
  renderer. Later: learn the renderer too.
- How do we find drops/section boundaries without labels on our corpus?

## Changelog

- 2026-12-11: first version.
- 2026-12-11: after `prior-art.md`. (1) Success test tightened as above.
  (2) Raw LM surprise is reported to track loudness/timbre closely, so E0/E1
  must control for acoustic novelty and treat entropy and forecast confidence
  as the more promising pre-drop signals. (3) Nobody seems to have probed a
  causal music LM for form; E1 on a 30 s-context model may be null, and
  form-level anticipation is expected to live in E2. (4) Novelty is narrower
  than first assumed: beat-scale (~0.5 s) forecast-driven motion exists;
  structural-scale causal anticipation in visuals appears open.
- 2026-12-11: after E1/E2 (`e1-e2-results.md`; 2,000-track corpus, 154 test
  tracks). The frozen LM state adds R² +0.031 over causal acoustics, mostly
  within 8 s; minutes of context add +0.013, growing with horizon. **Drop
  anticipation shows no margin over the acoustic baseline**, fake builds are
  not separated, and there is no repetition-aware behaviour. Belief 1 stands
  as the goal but is not yet demonstrated; belief 5 gets sharper: the
  suspected missing ingredient is *metrical* time (bars and phrases), not
  wall-clock context length. An oracle bar-grid test is the next rung.
- 2026-12-11: a blind critique of the first learned motion found intensity
  tracking contrast rather than level, ~0.5 s lag, and no beat pulse. The E3
  objective gains level-priced effort and a memoryless frame-aligned sync
  term.
- 2026-12-12: after E3 on the corpus (`e3-results.md`). The body works as a
  dancer (0.02 s accent lag, onset correlation ~0.85) but forecast-fed and
  reactive bodies are indistinguishable; visible pre-drop tension comes from
  the forecaster's drop probability, which is acoustic. Belief 3 (objective +
  body) is supported as a way to get dance without RL; belief 1 remains
  undemonstrated.
