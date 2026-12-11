"""Stage 2: features for every track on the volume.

    modal run cloud/features.py::check          # fp16 GPU vs fp32 CPU reference
    modal run cloud/features.py::time_one       # one batch, throughput
    modal run --detach cloud/features.py::main  # everything

Writes feat50/<name>.npz (50 Hz) and feat5/<name>.npz (5 Hz) per track."""

import os

import modal

app = modal.App("jammer-features")
vol = modal.Volume.from_name("jammer-data")


def bake():
    from transformers import MusicgenForConditionalGeneration

    MusicgenForConditionalGeneration.from_pretrained("facebook/musicgen-small")


image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.5.1", "transformers>=4.45,<5", "numpy", "scipy", "soundfile", "librosa", "matplotlib")
    .run_function(bake)
    .add_local_dir("src/jammer", "/root/jammer")
)
WINDOW, HOP = 1500, 500


def audio_path(name):
    return f"/data/audio/{name}.mp3"


def gpu_model(half=True):
    import torch
    from jammer import signals as S

    model = S.load_model().to("cuda")
    if half:
        model.decoder.half()
    torch.backends.cuda.matmul.allow_tf32 = True
    return model


def load(name):
    """CPU part: decode, acoustic features, 5 Hz pooling."""
    from jammer import pooled, signals as S

    try:
        audio = S.load_audio(audio_path(name))
    except Exception as e:
        return name, None, repr(e)
    if len(audio) < 60 * S.SR:
        return name, None, "shorter than 60 s"
    ac = S.acoustic_features(audio)
    return name, audio, (ac, pooled.pool_acoustic(ac))


@app.function(image=image, volumes={"/data": vol}, gpu="T4", cpu=4, memory=16384, timeout=3600, max_containers=10)
def extract_batch(names):
    import time
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import torch
    from jammer import batched, pooled

    os.makedirs("/data/feat50", exist_ok=True)
    os.makedirs("/data/feat5/case", exist_ok=True)
    os.makedirs("/data/feat50/case", exist_ok=True)
    names = [n for n in names if not os.path.exists(f"/data/feat5/{n}.npz")]
    t0 = time.time()
    model = gpu_model()
    stats = {"audio_s": 0.0, "gpu_s": 0.0, "failed": [], "done": 0}
    with ThreadPoolExecutor(3) as ex:
        for name, audio, rest in ex.map(load, names):
            if audio is None:
                stats["failed"].append((name, rest))
                continue
            ac, ac5 = rest
            t1 = time.time()
            codes = batched.encode(model, audio)
            nll, ent, hid, layers = batched.score(model, codes, WINDOW, HOP)
            torch.cuda.synchronize()
            stats["gpu_s"] += time.time() - t1
            np.savez(f"/data/feat50/{name}.npz", nll=nll, entropy=ent, codes=codes.cpu().numpy().T.astype(np.int16),
                     logmel=ac["logmel"].astype(np.float16), rms=ac["rms"], lowband=ac["lowband"], flux=ac["flux"])
            np.savez(f"/data/feat5/{name}.npz", **ac5, **pooled.pool_lm(nll, ent, hid), hidden_layers=np.array(layers))
            stats["audio_s"] += len(audio) / 32000
            stats["done"] += 1
    vol.commit()
    stats["wall_s"] = time.time() - t0
    return stats


def all_names():
    names = sorted(f[:-4] for f in os.listdir("/data/audio") if f.endswith(".mp3"))
    return names + sorted("case/" + f[:-4] for f in os.listdir("/data/audio/case") if f.endswith(".mp3"))


@app.function(image=image, volumes={"/data": vol}, timeout=6 * 3600)
def run_all(per_batch=40, limit=0):
    import json

    names = all_names()
    names = names[:limit] if limit else names
    batches = [names[i : i + per_batch] for i in range(0, len(names), per_batch)]
    tot = {"audio_s": 0.0, "gpu_s": 0.0, "wall_s": 0.0, "done": 0, "failed": []}
    for s in extract_batch.map(batches, return_exceptions=True):
        if isinstance(s, Exception):
            print("batch failed:", repr(s), flush=True)
            continue
        for k in tot:
            tot[k] += s[k]
        print(tot["done"], "done", round(tot["audio_s"] / max(tot["wall_s"], 1), 1), "x realtime per container", flush=True)
    if not limit:
        with open("/data/features.json", "w") as f:
            json.dump(tot, f)
        vol.commit()
    return tot


@app.function(image=image, volumes={"/data": vol}, gpu="T4", cpu=4, memory=16384, timeout=1800)
def check_remote(name="case/blokone_the_storm", seconds=150):
    """Half-precision batched GPU scoring against signals.extract on CPU."""
    import numpy as np
    import torch
    from jammer import batched, signals as S

    audio = S.load_audio(audio_path(name))[: seconds * S.SR]
    ref = S.extract(S.load_model(), audio, WINDOW, HOP)
    model = gpu_model()
    codes_gpu = batched.encode(model, audio)
    codes_ref = torch.from_numpy(ref["codes"].T.astype(np.int64)).cuda()
    out = {"codes_equal": float((codes_gpu == codes_ref).float().mean())}
    for tag, codes in (("same_codes", codes_ref), ("gpu_codes", codes_gpu)):
        nll, ent, hid, _ = batched.score(model, codes, WINDOW, HOP, batch=4)
        ok = (codes == codes_ref).all(0).cpu().numpy()
        out[tag] = {
            "nll_max_abs": float(np.abs(nll - ref["nll"])[ok].max()),
            "nll_mean_abs": float(np.abs(nll - ref["nll"])[ok].mean()),
            "entropy_max_abs": float(np.abs(ent - ref["entropy"])[ok].max()),
            "nll_5hz_max_abs": float(np.abs((nll - ref["nll"])[: len(nll) // 10 * 10].reshape(-1, 10, 4).mean(1)).max()),
            "hidden_l24_rel": float(np.abs(hid[:, 1].astype(np.float32) - ref["hidden_l24"].astype(np.float32)).mean()
                                    / np.abs(ref["hidden_l24"].astype(np.float32)).mean()),
            "mean_nll": [float(nll.sum(1).mean()), float(ref["nll"].sum(1).mean())],
        }
    return out


@app.local_entrypoint()
def check():
    print(check_remote.remote())


@app.local_entrypoint()
def time_one(n: int = 20):
    print(run_all.remote(per_batch=n, limit=n))


@app.local_entrypoint()
def main():
    print(run_all.remote())
