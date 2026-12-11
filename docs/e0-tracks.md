# E0 track set

Six full-length Creative Commons tracks from Internet Archive netlabel
releases, chosen because their loudness / low-band curves show unmistakable
build → drop and breakdown structure (checked on rendered curves, not titles;
see `out/e0/<name>.png` panel 2). Audio is not committed; fetch it with
`scripts/fetch_e0_tracks.sh` (plain `curl`, no API key) into `data/audio/`.

All six are CC BY-NC-ND: fine for private analysis, but the audio must not be
redistributed in modified form or used commercially. Screened and rejected
for lacking clear drops: Wontolla "The White Stag", Anchore State "Deep
Forest", Logical Disorder "Violent Playground", Detonador "Acelerador",
D-Fender + Rifhes "Warp Factory" (clipped master), D-Fender "El Exorcista"
(usable spare).

| file (`data/audio/`) | title | artist | genre | duration | licence | source |
|---|---|---|---|---|---|---|
| `blokone_the_storm.mp3` | The Storm | Blok One | drum & bass (neurofunk) | 5:27 | CC BY-NC-ND 3.0 | https://archive.org/details/tkep017 |
| `blokone_ghosts.mp3` | Ghosts For A Lifetime | Blok One | drum & bass | 7:05 | CC BY-NC-ND 3.0 | https://archive.org/details/tkep017 |
| `bandulu_living_death.mp3` | Living Death (Isaac Maya rmx) | Bandulu Dub | dubstep | 4:41 | CC BY-NC-ND 3.0 | https://archive.org/details/tkep010 |
| `cubicle_there_are_days.mp3` | There Are Days | Cubicle | drum & bass | 8:06 | CC BY-NC-ND 3.0 | https://archive.org/details/tkep010 |
| `prism_voyage_to_pluto.mp3` | Voyage To Pluto (original mix) | Prism | hard / uplifting trance | 4:48 | CC BY-NC-ND 2.5 | https://archive.org/details/tou210 |
| `redmann_scorpion.mp3` | Scorpion (Marc Burt remix) | Redmann | uplifting trance | 6:59 | CC BY-NC-ND 2.5 | https://archive.org/details/tou214 |

Download commands (what the script runs):

```sh
B=https://archive.org/download
curl -fL -o data/audio/blokone_the_storm.mp3      $B/tkep017/tkep017-b2-blokone-the_storm.mp3
curl -fL -o data/audio/blokone_ghosts.mp3         $B/tkep017/tkep017-b1-blokone-ghosts_for_a_lifetime.mp3
curl -fL -o data/audio/bandulu_living_death.mp3   $B/tkep010/tkep010-b-bandulu_dub-living_death-isaac_maya_rmx.mp3
curl -fL -o data/audio/cubicle_there_are_days.mp3 $B/tkep010/tkep010-a-cubicle-there_are_days.mp3
curl -fL -o data/audio/prism_voyage_to_pluto.mp3  $B/tou210/tou210c.mp3
curl -fL -o data/audio/redmann_scorpion.mp3       $B/tou214/tou214a.mp3
```
