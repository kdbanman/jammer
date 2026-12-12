# Corpus for E1/E2

2,000 full-length tracks from MTG-Jamendo plus the six E0 case-study tracks.
Audio lives only on the Modal volume `jammer-data` (`audio/<id>.mp3`,
`audio/case/*.mp3`); `docs/corpus.tsv` lists every track (id, split, artist,
title, licence, duration, tags). Nothing audio-derived is committed.

## Selection (`src/jammer/corpus.py`)

From `data/autotagging_genre.tsv`, `audio_licenses.txt` and
`data/raw.meta.tsv` of github.com/MTG/mtg-jamendo-dataset:

- at least one of the genre tags **techno, trance, house, dance, edm,
  drumnbass, dubstep, deephouse, club, eurodance, breakbeat** (the dataset's
  whole dance family; `electronic`, `minimal`, `idm`, `industrial` etc. alone
  do not qualify because they are mostly beatless or song-form material);
- duration 180-600 s;
- licence known and not NoDerivatives;
- shuffled with seed 0, then at most 8 tracks per artist (otherwise a few
  prolific uploaders dominate): 2,416 candidates from 625 artists. The first
  2,000 were taken; the rest was the reserve for failed downloads (not needed).

Tags are uploader-supplied and the scene is amateur-heavy: many tracks have
no build/drop form (see the drop counts in `e1-e2-results.md`).

## Fetch (`cloud/corpus.py`)

Per track from the unofficial storage endpoint
`https://prod-1.storage.jamendo.com/?trackid=<id>&format=mp32` (~200 kbps
VBR MP3), 8 concurrent connections with a 0.5 s pause each, up to 4 tries
with backoff. **2,000 of 2,000 succeeded** in 33 minutes, 2026-12-11. The six
case tracks come from `scripts/fetch_e0_tracks.sh` (archive.org).

## Splits

Whole artists are assigned (seed 0) to test, then val, until each holds at
least 150 tracks; the rest is train. No artist is in two splits.

| split | tracks | artists | hours | use |
|---|---|---|---|---|
| train | 1,695 | 472 | 137.5 | fitting, normalisation statistics |
| val | 151 | 44 | 13.4 | checkpoint selection |
| test | 154 | 40 | 11.8 | every reported number |
| case | 6 | 5 | 0.6 | E0 tracks; never trained on, not in test numbers |

Licences: by-nc-sa 970, by-sa 649, by 252, by-nc 129 (the case tracks are
by-nc-nd: private analysis only). Tag counts (a track can carry several):
dance 621, techno 580, house 519, trance 371, dubstep 160, club 148,
drumnbass 138, breakbeat 132, deephouse 66, eurodance 66, edm 45.

## Reproduce

```sh
pip install 'modal[api-proxy-support]'   # plain `modal` if no proxy is involved
M=/tmp/mtg; mkdir -p $M; B=https://raw.githubusercontent.com/MTG/mtg-jamendo-dataset/master
curl -sL -o $M/autotagging_genre.tsv $B/data/autotagging_genre.tsv
curl -sL -o $M/raw.meta.tsv $B/data/raw.meta.tsv
curl -sL -o $M/audio_licenses.txt $B/audio_licenses.txt
PYTHONPATH=src modal run --detach cloud/corpus.py::main --meta $M
PYTHONPATH=src modal run cloud/corpus.py::finish     # writes docs/corpus.tsv
```
