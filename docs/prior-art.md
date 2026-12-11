# Prior-art survey

Written 2026-12-11, after `motivation.md` and `beliefs.md`. Scope: what exists
that we can build on, and what already answers or contradicts our beliefs.

Provenance marks: **[V]** = checked against the source today (paper page, model
card, repo, or a live `curl`). **[M]** = from memory, not re-checked; verify
before relying on it. Unmarked sentences are our own inference.

---

## 1. Pretrained causal music models with open weights

What we need: a frozen model that reads real audio causally and gives, per
frame, (a) a next-token distribution (surprise, entropy) and (b) hidden states.

### MusicGen (Meta, NeurIPS 2023) — [paper](https://arxiv.org/abs/2306.05284), [card](https://huggingface.co/facebook/musicgen-small), [HF docs](https://huggingface.co/docs/transformers/model_doc/musicgen)

| Property | Value |
|---|---|
| Sizes [V] | small 300M (24 layers, d=1024), medium 1.5B (48 layers, d=1536), large 3.3B (48 layers, d=2048); plus `melody` and stereo variants |
| Tokenizer [V] | EnCodec, 32 kHz mono, stride 640 = 50 Hz, 4 RVQ codebooks of 2048 entries |
| Codebook layout [V] | "delay" pattern: codebook *k* lags codebook 1 by *k*-1 steps; one transformer step per frame, 1500 steps for 30 s |
| Decoder [V] | causal self-attention, cross-attention to T5 text encoding |
| Training [V] | 30 s crops sampled at random from full tracks; ~20k h licensed music (Meta internal, Shutterstock, Pond5); vocals removed |
| Positions [V] | sinusoidal, absolute; HF docs state a hard 30 s limit (1503 tokens) including any audio prompt |
| Null conditioning [V] | text condition dropped with p=0.2 in training (for CFG), so unconditional scoring is in-distribution |
| Licence [V] | code MIT, **weights CC-BY-NC 4.0** |
| Tooling [V] | `transformers` (`MusicgenForConditionalGeneration`) and `audiocraft` |

**Does scoring real audio work?** Yes, others do it, with caveats:

- Li, Liu, Wang, [*When Noise Lowers the Loss*](https://arxiv.org/abs/2602.02738) (ICASSP 2026) [V]
  teacher-force MusicGen small/medium/large/melody (and YuE) on 15 s real
  clips. Finding: injected white noise *lowers* NLL after a ~100 ms spike
  ("context amnesia": peak, assimilation, recovery). The loss responds to
  local texture far more than to global musical corruption. The paper does not
  say which text condition was used.
- Same authors, [*Do Music Generative Models Understand Musical Qualities?*](https://arxiv.org/abs/2609.37710)
  (ISMIR 2026) [V]: MusicGen loss, entropy and SAE features of hidden states
  predict human quality ratings on five benchmarks; SAE latents carry most of
  the signal, loss/entropy less.

**Which layers?** No layer sweep for *structure* exists for MusicGen (see §3).
For theory concepts: Wei et al., [*Do Music Generation Models Encode Music Theory?*](https://arxiv.org/abs/2410.00872)
(ISMIR 2024) [V] probe MusicGen and Jukebox decoder states; detectability
varies by layer and size, deeper layers generally better with a dip near the
output (per search summary, not re-read in full). A NeurIPS 2024 workshop
[pilot](https://neurips.cc/virtual/2024/105747) reports the same trend.
[SMITIN](https://arxiv.org/abs/2404.02252) (MERL) finds some concepts live in a
few attention heads. For Jukebox, Castellon et al.
([arXiv 2107.05677](https://arxiv.org/abs/2107.05677)) found the middle layer
(36 of 72) best [M]. Plan: sweep layers; do not assume the last layer.

### Magenta RealTime (Google) — [paper](https://arxiv.org/abs/2508.04651), [MRT-2 card](https://huggingface.co/google/magenta-realtime-2)

- **v1** [V]: encoder-decoder (T5-style), ~760M; SpectroStream codec, 48 kHz
  stereo, 25 Hz; 2 s chunks conditioned on **10 s** of coarse history (first 4
  RVQ levels). ~190k h instrumental stock music. Paper says 10 s context does
  not produce longer-term song structure.
- **MRT-2** [V]: decoder-only, frame-wise autoregression (12 RVQ tokens per
  25 Hz frame), `small` 230M / `base` 2.4B, windowed attention with a **20 s
  effective receptive field**, ~71k h training data. Trained in JAX; MLX
  exports. No documented hidden-state API.
- Licence [V]: code Apache-2.0, **weights CC-BY-4.0** (plus usage terms).
- Precedent: AHEADance (§4) uses frozen MRT-2-small forecasts of future hidden
  states. This is the closest existing use to ours.

### Others

| Model | Causal? | Note |
|---|---|---|
| [Jukebox](https://openai.com/index/jukebox/) | yes (AR over VQ-VAE codes) | noncommercial licence [V]; 5B, slow, ~24 s top-level context [M]; archived. EDGE uses its features. |
| [YuE](https://arxiv.org/abs/2503.08638) | yes (LLaMA2-style, two-stage, X-Codec) | Apache-2.0 [V]; lyrics-to-song with vocals, 7B stage-1; long context but heavy and off-genre. Reports of a later NC-licensed v2 are unverified. |
| SongGen, SongBloom, Muse, MiniMax Music 3.0 (2025-26) | AR or AR+diffusion | open weights per search results, all song/lyrics oriented; not examined. |
| [Stable Audio Open](https://huggingface.co/stabilityai/stable-audio-open-1.0) | **no** (latent diffusion) | no per-frame likelihood; Stability community licence. |
| [MERT](https://huggingface.co/m-a-p/MERT-v1-330M), [MuQ](https://huggingface.co/OpenMuQ/MuQ-large-msd-iter), [MusicFM](https://huggingface.co/minzwon/MusicFM) | **no** (bidirectional masked-prediction encoders) | MERT and MuQ CC-BY-NC, MusicFM MIT [V]. Best published structure probes (§3), but any frame sees its future. Usable causally only by re-encoding a truncated window per step (costly, right edge off-distribution). No surprise signal. |
| MusicLM open reimplementations | - | no trustworthy open weights found; not pursued. |

### Recommendation

- **Primary: MusicGen** (`small` to iterate, `medium` for results). PyTorch,
  first-class HF support, 30 s causal context (longest of the practical
  options), trained with null conditioning, and the only model with published
  teacher-forced-loss and probing studies. Cost: NC weights.
- **Fallback: Magenta RealTime 2** (`small`). Permissive weights, genuinely
  streaming, and a published recipe for hidden-state forecasts. Cost: JAX/MLX
  stack, 20 s receptive field, no hidden-state API, 25 Hz.

### Gotchas

1. **Context is 30 s, absolute positions.** Slide a 30 s window with a hop of
   5-10 s and keep only the last hop's frames, so every scored frame has
   >= 20 s of context. Absolute sinusoidal positions mean no KV-cache reuse
   across windows; each window is a fresh forward pass (cheap: 1500 steps,
   no sampling).
2. **Cold start.** The first seconds of any window have inflated loss. Never
   stitch window starts into the signal.
3. **Delay pattern.** Logits at step *s* belong to codebook *k* at frame
   *s-k+1*. Undo the delay before summing NLL per frame. In `audiocraft`,
   `lm.compute_predictions(codes, conditions)` returns undelayed logits plus a
   mask [M]; in `transformers` the delay mask must be built by hand [M].
4. **Report codebook 1 separately.** Higher RVQ levels are near-noise residuals;
   their NLL will dominate the sum and track texture (consistent with Li et al.).
5. **Position-in-track is unknown to the model.** Training crops were random
   30 s windows, so "we are 2 minutes in" is not represented.
6. **Surprise is not novelty-free.** See §2: audio-LM surprisal mostly tracks
   loudness and timbre change. Always compare against an acoustic baseline.

---

## 2. Musical expectation and surprise

- **IDyOM** (Pearce 2005; [2018 review](https://doi.org/10.1111/nyas.13654)) [M]:
  variable-order Markov model over symbolic melody, long-term (corpus) plus
  short-term (this piece) models combined. Its **information content**
  (surprise) and **entropy** (uncertainty) predict listener expectancy
  ratings, EEG and segmentation. Monophonic symbolic only [V].
- **Abdallah & Plumbley**, [*Information dynamics*](https://core.ac.uk/download/30696123.pdf)
  (Connection Science 2009) [V]: adds **predictive information rate** (PIR):
  how much the current observation reduces uncertainty about the *future*,
  given the past. Low for both constant/periodic and fully random processes,
  which gives an inverted-U account of interest. PIR is the closest formal
  cousin of our "motion carries information about the future" objective.
- **Huron, ITPRA** (*Sweet Anticipation*, 2006) [M]: five responses around an
  event: Imagination, **Tension** (pre-event, scales with certainty that
  something is coming), Prediction, Reaction, Appraisal. Anticipation in
  listeners is a pre-event *tension* response to a confident forecast, not a
  response to surprise.
- **Cheung et al. 2019**, [Current Biology](https://pubmed.ncbi.nlm.nih.gov/31708393/) [V]:
  80k chords from Billboard songs. Pleasure depends on the **interaction** of
  uncertainty and surprise: high for low-uncertainty/high-surprise and for
  high-uncertainty/low-surprise. Amygdala, hippocampus and auditory cortex
  track the interaction; nucleus accumbens tracks uncertainty alone.
  Gold et al. 2019 (J. Neurosci.) report the matching inverted-U for melodies.
- **Neural surprisal on audio:**
  - Bjare, Cantisani, Lattner, Widmer, [*Estimating Musical Surprisal in Audio*](https://arxiv.org/abs/2501.07474)
    (ICASSP 2025) [V]: AR transformer on autoencoder latents. IC drops with
    repetition; later segment types have higher IC; IC correlates with
    **timbral variation and loudness**, less with dissonance, rhythm, onset
    density; tested against EEG. Code: `sonycslparis/audioic`.
  - Bjare, Lattner, Widmer, [ISMIR 2025](https://arxiv.org/abs/2508.05306) [V]:
    IC from autoregressive diffusion models; evaluated on pitch surprisal and
    **segment boundary detection**; noise level selects the granularity of
    surprise.
  - Masclef & Keller, [*Deep Generative Models of Music Expectation*](https://arxiv.org/abs/2310.03500) [V]:
    diffusion-model surprisal has a negative-quadratic relation to liking,
    competitive with IDyOM.
  - Li et al. 2026 (§1): MusicGen loss and entropy relate to human ratings but
    are texture-dominated.

**Signals the literature treats as meaningful:** surprise (IC), entropy, their
interaction, the *drop in IC under repetition*, and PIR. Nobody found raw
audio-LM surprise to be a clean structural signal on its own.

---

## 3. Structure, boundaries and drops

- **Probing for structure.** Toyama et al. (Sony), [*Do Foundational Audio Encoders Understand Music Structure?*](https://arxiv.org/abs/2512.17209)
  (ICASSP 2026) [V]: linear probes on Harmonix for MusicFM, MERT, AudioMAE,
  MULE, EnCodec, DAC, PANNs, PaSST, CLAP, OpenL3. MusicFM best (boundary
  HR.5F 54.2; function accuracy 68.1). Masked-LM training on music helps;
  they *hypothesise* MusicFM's 30 s context (vs 5 s for MERT) is why.
  **Autoregressive models (Jukebox, SoniDo) were excluded as too costly, and
  MusicGen was not tested.** Earlier Harmonix probing protocol:
  [Won et al. 2023](https://arxiv.org/abs/2311.03318).
- **Gap:** we found no probe of any causal music LM for sections, repetition
  or upcoming boundaries. E1 would be new evidence either way.
- **Drop detection.** Yadati, Larson, Liem, Hanjalic, [ISMIR 2014](https://archives.ismir.net/ismir2014/paper/000297.pdf) [V]:
  content-based drop detection, SoundCloud timed comments as weak labels;
  [MediaEval 2014](https://ceur-ws.org/Vol-1263/mediaeval2014_submission_88.pdf)
  ran a drop task; a TU Delft follow-up covers drop/build/break with
  [temporally noisy labels](https://repository.tudelft.nl/record/uuid:df31b873-e0d8-4a33-aac1-e098f133f04e).
  Hobby detector: [felixmeyer6/drop-detector](https://github.com/felixmeyer6/drop-detector)
  (self-reported F1 0.95, unverified). All are offline detectors that compare
  audio before and after the impact. No labelled open-audio drop dataset found.
- **Section-annotated datasets.**
  - [Harmonix Set](https://github.com/urinieto/harmonixset) [V]: 912 Western
    pop tracks (includes dance/EDM [M]); beats, downbeats, labelled segments.
    **No audio**: mel spectrograms (1.2 GB) and YouTube URLs only.
  - [SALAMI](https://ddmal.music.mcgill.ca/research/salami/annotation) [V]:
    annotations public; a script fetches the Internet Archive subset (a few
    hundred live recordings [M]); the rest is commercial audio.
  - Both are evaluation sets at best, and neither is EDM-focused.
- **Labels for our corpus:** run an off-the-shelf structure analyser trained on
  Harmonix (e.g. All-In-One [M]) or a drop detector over Jamendo tracks, and
  hand-verify a few dozen for the headline test.

---

## 4. Learned visualisation and music-to-motion

- **Dance generation (offline).** AIST++/FACT (2021), Bailando (2022),
  [EDGE](https://arxiv.org/abs/2211.10658) (CVPR 2023; frozen Jukebox features,
  diffusion over 5 s clips [V]). These condition each motion clip on the whole
  music clip, i.e. they see the future; "anticipation" is free and invisible.
  Lesson we keep: frozen music-LM features beat hand features (EDGE).
- **Dance generation (streaming).**
  - [DiscoForcing](https://arxiv.org/abs/2605.28491) (ICML 2026) [V]: causal
    music encoder (sliding window, no lookahead) plus diffusion forcing, 30 fps.
    States that causality removes anticipatory cues; handles drops reactively.
  - **[AHEADance: Anticipatory Humanoid Dance from Streaming Audio](https://arxiv.org/abs/2611.13370)**
    (arXiv, Nov 2026) [V]: a frozen causal music model (MRT-2 small) forecasts
    future hidden states from the heard prefix (mean of 8 sampled
    continuations, 14 states at 25 Hz, **~0.5 s horizon**), weighted by a
    learned reliability score, and drives a Unitree G1 robot. Forecasts carry
    ~95% of the beat-timing information of the true future. The authors state
    forecasts anticipate regular structure (beats) but **not abrupt changes**;
    the robot reacts to a sudden stop ~1 s late. No drop or section analysis.
- **Learned audio-reactive visuals.** [Lucid Sonic Dreams](https://pypi.org/project/lucidsonicdreams)
  (StyleGAN latent walks from onset/chroma), Brouwer's
  [audio-reactive StyleGAN](https://jcbrouwer.github.io/assets/audio-reactive-stylegan/paper.pdf)
  and thesis on self-supervised audio-reactive synthesis,
  [TräumerAI](https://arxiv.org/abs/2102.04680) (music embedding to StyleGAN
  style). Recent music-to-video diffusion (MusicInfuser, YingVideo-MV, MVAA)
  aligns to detected beats. All are reactive or offline; none uses a predictive
  model's beliefs.
- **Products that mention prediction.** [Time-line Live](https://time-line.io/) [V]
  claims ML prediction of upcoming builds, drops and fake drops for lighting
  via OSC/MIDI; it analyses tracks "as they load" on DJ decks, so it appears to
  read the whole file (not causal); no method published.
  [DropLight](https://github.com/Guciolek/DropLight) analyses the whole track
  ahead of time. [Lightjams](https://www.lightjams.com/musicToDMX.html) detects
  build-up and drop in real time (reactive).
- **Expectation tools without visuals.** IRIDyOM (ICCC 2026) exposes IDyOM
  curves live in Ableton; Cont's [*Modeling Musical Anticipation*](https://escholarship.org/content/qt4nv162ms/qt4nv162ms.pdf)
  (2008) treats anticipation as a design principle for live computer music.

### Novelty verdict

We found **no** published music visualisation whose visuals are driven by a
predictive model's beliefs about the future under strict causality. But the
claim must be narrowed:

- "Frozen causal music LM forecasts drive a body that moves ahead of the
  music" **is already published** (AHEADance, one month old), at beat scale
  (0.5 s) and for a robot.
- "Lighting that anticipates drops" exists commercially, by reading the file
  ahead.
- What remains ours: **structural-scale anticipation (seconds to tens of
  seconds: builds, drops, breakdowns, repetition) under strict causality, in
  an abstract visual, with the motion trained to be informative about the
  future.** AHEADance explicitly reports failing at abrupt changes, which is
  exactly our target.

Searches were a few dozen queries, not exhaustive; NIME/ICMC art projects and
non-English work could hide counter-examples.

---

## 5. Open-licensed corpora with full-length tracks

### MTG-Jamendo — [repo](https://github.com/MTG/mtg-jamendo-dataset)

- 55,701 full tracks (`raw_30s` = tracks of at least 30 s, not 30 s clips) [V].
  `data/autotagging_genre.tsv`: 55,215 tracks, 95 genre tags, columns
  `TRACK_ID ARTIST_ID ALBUM_ID PATH DURATION TAGS` [V].
- Our counts from that file today: 15,389 tracks carry an electronic-family
  tag; **8,118 carry a dance tag** (techno, trance, house, dance, edm,
  drumnbass, dubstep, deephouse, club, eurodance, breakbeat), of which 6,608
  are 3-10 min long (542 h).
- Licences [V]: per-track in `audio_licenses.txt` (repo root). Counts:
  by-nc-sa 21,399; by-nc-nd 15,584; by-sa 9,933; by-nd 3,303; by 3,122;
  by-nc 2,274. Metadata CC BY-NC-SA. Whole dataset: non-commercial research
  only. **About a third of tracks are NoDerivatives**; exclude them from any
  published video.
- Bulk download [V]: `scripts/download/download.py`, 100 tars per variant, tar
  `NN` holds tracks whose id ends in `NN`. `audio` = 320 kbps MP3, 508 GB;
  `audio-low` = mono LAME V2, 156 GB (tar 00 is 1.66 GB), files named
  `NN/<id>.low.mp3`. A genre subset is spread across all 100 tars, so the tars
  are the wrong tool for 1-3k tracks.

```bash
git clone https://github.com/MTG/mtg-jamendo-dataset && cd mtg-jamendo-dataset
pip install -r scripts/requirements.txt
python3 scripts/download/download.py --dataset raw_30s --type audio-low \
    --from mtg-fast /data/jamendo --unpack --remove      # all 156 GB
# direct tar URL (HTTP range supported, HEAD 200 today):
# https://cdn.freesound.org/mtg-jamendo/raw_30s/audio-low/raw_30s_audio-low-00.tar
```

The CDN returned 503 on our first three attempts and 200 a few minutes later;
the script's "re-run to resume" advice applies. `--from mtg` now just
redirects to the same CDN.

- **Single track by id, no API key** [V] (undocumented Jamendo storage
  endpoint; HEAD 200 and a ranged GET returned MP3 data today):

```bash
# id = digits of TRACK_ID without leading zeros, e.g. track_1376256 -> 1376256
curl -L -o 1376256.mp3 "https://prod-1.storage.jamendo.com/?trackid=1376256&format=mp32"
# format=mp31 -> 96 kbps (2.0 MB for 166 s); mp32 -> ~200 kbps VBR (4.1 MB);
# format=flac -> 20 MB, also 200. ogg1 -> 403. mp3d.jamendo.com / mp3l.jamendo.com also answer.
```

  The official API (`api.jamendo.com/v3.0`) rejects requests without a
  `client_id` [V]. The storage endpoint is unofficial: rate-limit (1-2
  requests/s), cache, and expect it to break without notice.

- **Recipe for a ~2k-track dance subset** (est. 8 GB at mp32):

```bash
curl -sO https://raw.githubusercontent.com/MTG/mtg-jamendo-dataset/master/data/autotagging_genre.tsv
curl -sO https://raw.githubusercontent.com/MTG/mtg-jamendo-dataset/master/audio_licenses.txt
tr -d '\r' < autotagging_genre.tsv | awk -F'\t' 'NR>1 && $5>=180 && $5<=600 {
  for(i=6;i<=NF;i++) if($i ~ /genre---(techno|trance|house|dance|edm|drumnbass|dubstep|deephouse|club|eurodance|breakbeat)$/)
    {sub(/.*\//,"",$4); sub(/\.mp3/,"",$4); print $4; break}}' | shuf -n 2000 > ids.txt
# then drop ids whose audio_licenses.txt entry contains "-nd/", and:
while read id; do curl -sL -o "$id.mp3" "https://prod-1.storage.jamendo.com/?trackid=$id&format=mp32"; sleep 0.7; done < ids.txt
```

  Split train/test **by artist** (`ARTIST_ID`), as the dataset's own splits do.
- Hugging Face copies exist ([rkstgr/mtg-jamendo](https://huggingface.co/datasets/rkstgr/mtg-jamendo),
  228 tars of ~0.5 GB, 2022, loader script) but are unofficial and mislabel the
  licence as Apache-2.0.
- Caveat: Jamendo "dance/house/trance" is amateur-heavy and tags are
  uploader-supplied. Expect many tracks without a clear build-drop form;
  filter with a drop detector.

### FMA — [repo](https://github.com/mdeff/fma)

- `fma_full.zip`: 106,574 untrimmed tracks, 161 genres, one 943.6 GB zip;
  `fma_large.zip`: same tracks **clipped to 30 s**, 100.3 GB (useless for
  structure); `fma_metadata.zip` 358 MB. All three URLs under
  `https://os.unil.cloud.switch.ch/fma/` returned 200 today [V].
- A subset needs either the whole zip or ranged reads of zip members (e.g.
  `remotezip`; untested here). Per-track CC licences are in the metadata.
- Electronic is one of the largest top-level genres [M].

### Others

Harmonix/SALAMI: annotations only (§3). No open full-length EDM corpus with
drop labels was found. MTG-Jamendo is the practical choice.

---

## 6. Where our beliefs are contradicted or already answered

1. **Belief 6 / open question 1 (is 20-30 s enough?).** Mostly answered, and
   not in our favour. The Magenta RT authors say 10 s of context yields no
   long-term structure; AHEADance finds frozen-LM forecasts carry beats but
   not abrupt changes; MusicGen never saw more than a random 30 s crop.
   Expect the frozen LM to supply phrase-level expectation and E2 to supply
   everything about form. Belief 5 is supported.
2. **Belief 4 (surprise as a legible signal).** Raw audio-LM surprise is
   largely loudness and timbre change (Bjare 2025), and MusicGen's loss
   *falls* under noise (Li 2026). E0 will "pass" trivially because loud
   changes are structured at musical timescales. E0 needs a control: surprise
   residual after regressing out causal acoustic novelty, and codebook-1 NLL
   separately.
3. **Belief 4 again.** The psychology says anticipation is a pre-event tension
   response to a *confident* forecast (Huron), and pleasure tracks the
   surprise x uncertainty interaction (Cheung). Entropy and multi-horizon
   forecast confidence matter more for "before the drop" than surprise does.
   Surprise is the signal *at* the event.
4. **First success test is too easy as written.** A build-up is itself audible
   (risers, snare rolls, filter sweeps); classic drop detectors key on it. A
   reactive visualiser with a "riser detector" also changes before the drop.
   The test needs cases where acoustics and expectation diverge: fake drops,
   builds that resolve late, second vs first occurrence of the same build, and
   a matched mel-feature baseline (E1 already has one; make it the headline).
5. **Belief 1 novelty.** Forecast-driven anticipatory motion from a frozen
   causal music LM exists (AHEADance). Our novelty is the timescale and the
   objective, not the idea of anticipation.
6. **Belief 3 (motion informative about the future).** Not contradicted;
   formally it is Abdallah & Plumbley's predictive information, applied to the
   motion channel. Worth citing and borrowing: a signal with high PIR is
   neither periodic nor random, which is also a decent definition of a good
   dance.
7. **Pretrained-first has a causal/bidirectional trade.** The encoders known
   to represent structure best (MusicFM, MERT) are bidirectional. No one has
   shown a causal LM's states encode sections. E1 is a real experiment, with a
   real chance of a null result on MusicGen.
8. **Licences.** MusicGen weights and most of Jamendo are non-commercial; a
   third of Jamendo is NoDerivatives. Fine for research; constrains demos.
