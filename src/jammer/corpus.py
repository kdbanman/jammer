"""Track selection and artist split for the MTG-Jamendo dance subset.

Pure metadata, no audio. `candidates` gives a seeded, ordered list of
eligible tracks; the fetcher walks it until enough downloads succeed;
`split_by_artist` then assigns whole artists to test / val / train."""

import csv
import random
import re

TAGS = ["techno", "trance", "house", "dance", "edm", "drumnbass", "dubstep",
        "deephouse", "club", "eurodance", "breakbeat"]
MIN_S, MAX_S = 180.0, 600.0
MAX_PER_ARTIST = 8
SEED = 0


def read_licences(path):
    """audio_licenses.txt -> {track number: licence url}."""
    out = {}
    blocks = open(path, encoding="utf-8", errors="replace").read().replace("\r", "").split("\n\n")
    for b in blocks:
        lines = b.strip().split("\n")
        m = re.search(r"/(\d+)\.mp3$", lines[0])
        u = re.search(r"https?://creativecommons\.org/licenses/[^\s]+", b)
        if m and u:
            out[int(m.group(1))] = u.group(0)
    return out


def read_meta(path):
    """raw.meta.tsv -> {track number: (title, artist name)}."""
    out = {}
    for r in csv.reader(open(path, encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE):
        if r[0].startswith("track_"):
            out[int(r[0][6:])] = (r[3], r[4])
    return out


def candidates(genre_tsv, licences, meta, seed=SEED):
    """Eligible tracks in a seeded random order, at most MAX_PER_ARTIST per
    artist. Each is a dict with id, artist_id, artist, title, licence, tags,
    duration."""
    rows = []
    for r in csv.reader(open(genre_tsv, encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE):
        if not r[0].startswith("track_"):
            continue
        tid, dur = int(r[0][6:]), float(r[4])
        tags = [t.split("---")[1] for t in r[5:]]
        lic = licences.get(tid, "")
        if not (MIN_S <= dur <= MAX_S) or not set(tags) & set(TAGS) or not lic or "-nd/" in lic:
            continue
        title, artist = meta.get(tid, ("", ""))
        rows.append(dict(id=tid, artist_id=r[1], artist=artist, title=title, licence=lic,
                         tags=",".join(tags), duration=dur))
    rows.sort(key=lambda x: x["id"])
    random.Random(seed).shuffle(rows)
    seen, out = {}, []
    for x in rows:
        seen[x["artist_id"]] = seen.get(x["artist_id"], 0) + 1
        if seen[x["artist_id"]] <= MAX_PER_ARTIST:
            out.append(x)
    return out


def split_by_artist(rows, n_test=150, n_val=150, seed=SEED):
    """Adds 'split' to each row: whole artists go to test, then val, until
    each holds at least its quota; the rest is train."""
    artists = sorted({x["artist_id"] for x in rows})
    random.Random(seed).shuffle(artists)
    count = {}
    for x in rows:
        count[x["artist_id"]] = count.get(x["artist_id"], 0) + 1
    where, have = {}, {"test": 0, "val": 0}
    for a in artists:
        s = "test" if have["test"] < n_test else "val" if have["val"] < n_val else "train"
        where[a] = s
        if s != "train":
            have[s] += count[a]
    for x in rows:
        x["split"] = where[x["artist_id"]]
    return rows
