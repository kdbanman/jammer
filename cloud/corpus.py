"""Stage 1: fetch the corpus into the Modal volume `jammer-data`.

    modal run --detach cloud/corpus.py --meta <dir with the three MTG files>

<dir> holds autotagging_genre.tsv, audio_licenses.txt and raw.meta.tsv from
github.com/MTG/mtg-jamendo-dataset. Writes audio/<id>.mp3, audio/case/*.mp3
and corpus.json on the volume; `finish` writes docs/corpus.tsv locally."""

import json
import os

import modal

app = modal.App("jammer-corpus")
vol = modal.Volume.from_name("jammer-data", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl")
    .pip_install("requests")
    .add_local_file("scripts/fetch_e0_tracks.sh", "/repo/scripts/fetch_e0_tracks.sh")
)
URL = "https://prod-1.storage.jamendo.com/?trackid={}&format=mp32"


def fetch_one(tid, path):
    """True if a plausible MP3 ends up at `path`."""
    import time

    import requests

    if os.path.exists(path) and os.path.getsize(path) > 500_000:
        return True
    for attempt in range(4):
        try:
            r = requests.get(URL.format(tid), timeout=120, headers={"User-Agent": "research-fetch"})
            b = r.content
            if r.status_code == 200 and len(b) > 500_000 and (b[:3] == b"ID3" or b[0] == 0xFF):
                with open(path, "wb") as f:
                    f.write(b)
                return True
            if r.status_code in (403, 404):
                return False
        except requests.RequestException:
            pass
        time.sleep(2 * 2**attempt)
    return False


@app.function(image=image, volumes={"/data": vol}, timeout=3 * 3600, cpu=2)
def fetch(cands, want=2000, workers=8):
    """Walk the ordered candidates, 8 at a time, until `want` are on disk."""
    import subprocess
    import time
    from concurrent.futures import ThreadPoolExecutor

    os.makedirs("/data/audio/case", exist_ok=True)
    subprocess.run(["bash", "/repo/scripts/fetch_e0_tracks.sh"], check=False)
    subprocess.run("cp -n /repo/data/audio/*.mp3 /data/audio/case/", shell=True, check=False)
    vol.commit()

    def job(x):
        ok = fetch_one(x["id"], f"/data/audio/{x['id']}.mp3")
        time.sleep(0.5)
        return ok

    got, failed, i, t0 = [], [], 0, time.time()
    with ThreadPoolExecutor(workers) as ex:
        while len(got) < want and i < len(cands):
            batch = cands[i : i + min(want - len(got), 200)]
            i += len(batch)
            for x, ok in zip(batch, ex.map(job, batch)):
                (got if ok else failed).append(x)
            vol.commit()
            print(f"{len(got)} ok, {len(failed)} failed, {time.time() - t0:.0f}s", flush=True)
    out = {"tracks": got, "failed": [x["id"] for x in failed], "case": sorted(os.listdir("/data/audio/case"))}
    with open("/data/corpus.json", "w") as f:
        json.dump(out, f)
    vol.commit()
    return {"ok": len(got), "failed": len(failed), "case": out["case"]}


@app.function(image=image, volumes={"/data": vol}, timeout=600)
def read_result():
    return json.load(open("/data/corpus.json"))


@app.local_entrypoint()
def main(meta: str, want: int = 2000):
    from jammer import corpus as C

    cands = C.candidates(f"{meta}/autotagging_genre.tsv", C.read_licences(f"{meta}/audio_licenses.txt"),
                         C.read_meta(f"{meta}/raw.meta.tsv"))
    print(len(cands), "candidates")
    print(fetch.remote(cands, want))


@app.local_entrypoint()
def finish():
    """Split by artist and write the tracked manifest."""
    from collections import Counter

    from jammer import corpus as C

    res = read_result.remote()
    rows = C.split_by_artist(res["tracks"])
    cols = ["id", "split", "artist_id", "artist", "title", "licence", "duration", "tags"]
    with open("docs/corpus.tsv", "w", encoding="utf-8") as f:
        f.write("\t".join(cols) + "\n")
        for x in sorted(rows, key=lambda x: x["id"]):
            f.write("\t".join(str(x[c]).replace("\t", " ") for c in cols) + "\n")
    print(Counter(x["split"] for x in rows), "failed:", res["failed"], "case:", res["case"])
