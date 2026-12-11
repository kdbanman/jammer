#!/usr/bin/env bash
# Download the E0 track set (see docs/e0-tracks.md) into data/audio/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/audio
get() { [ -s "data/audio/$1" ] || curl -fL --retry 3 -o "data/audio/$1" "https://archive.org/download/$2"; }
get blokone_the_storm.mp3        tkep017/tkep017-b2-blokone-the_storm.mp3
get blokone_ghosts.mp3           tkep017/tkep017-b1-blokone-ghosts_for_a_lifetime.mp3
get bandulu_living_death.mp3     tkep010/tkep010-b-bandulu_dub-living_death-isaac_maya_rmx.mp3
get cubicle_there_are_days.mp3   tkep010/tkep010-a-cubicle-there_are_days.mp3
get prism_voyage_to_pluto.mp3    tou210/tou210c.mp3
get redmann_scorpion.mp3         tou214/tou214a.mp3
ls -l data/audio
