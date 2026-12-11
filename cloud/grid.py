"""Stage 5: offline (NON-CAUSAL) beat and downbeat grid per track with beat_this.

    modal run cloud/grid.py::time_one
    modal run --detach cloud/grid.py::main      # grid/<name>.npz: beats, downbeats (s)"""

import os

import modal

app = modal.App("jammer-grid")
vol = modal.Volume.from_name("jammer-data")


def bake():
    from beat_this.inference import Audio2Beats

    Audio2Beats(checkpoint_path="final0", device="cpu", dbn=False)


image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("torch==2.5.1", "torchaudio==2.5.1", "numpy", "scipy", "soundfile", "librosa", "soxr", "einops",
                 "rotary-embedding-torch", "tqdm", "git+https://github.com/CPJKU/beat_this.git")
    .run_function(bake)
)


def load(name):
    import librosa

    try:
        y, sr = librosa.load(f"/data/audio/{name}.mp3", sr=22050, mono=True)
        return name, y, sr
    except Exception as e:
        return name, None, repr(e)


@app.function(image=image, volumes={"/data": vol}, gpu="T4", cpu=4, memory=8192, timeout=3600, max_containers=8)
def grid_batch(names):
    import time
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    from beat_this.inference import Audio2Beats

    os.makedirs("/data/grid/case", exist_ok=True)
    names = [n for n in names if not os.path.exists(f"/data/grid/{n}.npz")]
    t0 = time.time()
    a2b = Audio2Beats(checkpoint_path="final0", device="cuda", dbn=False)
    done, audio_s = 0, 0.0
    with ThreadPoolExecutor(3) as ex:
        for name, y, sr in ex.map(load, names):
            if y is None:
                continue
            beats, downbeats = a2b(y, sr)
            np.savez(f"/data/grid/{name}.npz", beats=np.asarray(beats, np.float32), downbeats=np.asarray(downbeats, np.float32))
            done += 1
            audio_s += len(y) / sr
    vol.commit()
    return {"done": done, "audio_s": audio_s, "wall_s": time.time() - t0}


@app.function(image=image, volumes={"/data": vol}, timeout=3 * 3600)
def run_all(per_batch=50, limit=0):
    names = sorted(f[:-4] for f in os.listdir("/data/audio") if f.endswith(".mp3"))
    names += sorted("case/" + f[:-4] for f in os.listdir("/data/audio/case") if f.endswith(".mp3"))
    names = names[:limit] if limit else names
    tot = {"done": 0, "audio_s": 0.0, "wall_s": 0.0}
    for s in grid_batch.map([names[i : i + per_batch] for i in range(0, len(names), per_batch)], return_exceptions=True):
        if isinstance(s, Exception):
            print("batch failed:", repr(s), flush=True)
            continue
        for k in tot:
            tot[k] += s[k]
        print(tot, flush=True)
    return tot


@app.local_entrypoint()
def time_one(n: int = 20):
    print(run_all.remote(per_batch=n, limit=n))


@app.local_entrypoint()
def main():
    print(run_all.remote())
