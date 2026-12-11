"""Stage 4: per-track exports, shards and manifest under export/ on the volume.

    modal run cloud/export.py                      # picks the best long run by val loss
    modal deploy cloud/export.py                   # file endpoint, guarded by the token in export_token.txt
                                                   # on the volume (written by the export, outside export/)
    modal run cloud/export.py::test --url <url>    # checks auth, ranges and checksums from inside Modal

Layout of export/: README.md, index.json, manifest.json, models/, tracks/<name>.npz,
audio/<name>.mp3 (test + case splits only), shards/*.tar (<= 500 MB each)."""

import json
import os

import modal

app = modal.App("jammer-export")
vol = modal.Volume.from_name("jammer-data")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.5.1", "numpy", "scipy", "librosa")
    .add_local_dir("src/jammer", "/root/jammer")
)
web_image = modal.Image.debian_slim(python_version="3.12").pip_install("fastapi[standard]>=0.115", "starlette>=0.40")
X = "/data/export"
TOKEN_FILE = "/data/export_token.txt"
SHARD = 500 * 1000 * 1000

README = """# jammer E1/E2 export

All per-track arrays are 5 Hz and indexed by *forecast step* t, whose time is
(t + 1) * 0.2 s. Everything not named label_* is causal under the project's
availability rule: row t depends only on audio before t * 0.2 s (features of
pooled steps <= t - 1), so it may be shown at time (t + 1) * 0.2 s.

tracks/<name>.npz
  d[T, 9]             descriptor (8 coarse log-mel bands low->high, flux), z-scored with
                      train statistics; row t describes audio in [(t-1)/5, t/5) s
  rms_db[T]           same alignment, dB
  nll[T], entropy[T]  MusicGen-small totals over 4 codebooks (nats/frame), same alignment
  long_mu, long_logvar[T, 6, 9]   forecast of the change of d (mean over the window minus
                      mean of the last 2 s available) for windows (0,1],(1,2],(2,4],(4,8],
                      (8,16],(16,32] s ahead; float16
  long_pdrop[T, 6]    P(a drop onset falls in the window)
  long_hidden[T, 256] final-layer state of the long model; float16
  short_mu, short_logvar, short_pdrop   the same from A-short
  label_drops[n]      drop onset times in s (NON-CAUSAL detector)
  label_build[T]      causal acoustic build detector, aligned like d (analysis label)
  label_repeat_pairs[n, 5]  (start1_s, start2_s, span_s, similarity, continuation_similarity);
                      NON-CAUSAL
index.json   one entry per track: name, split, jamendo_id, artist, title, licence, duration, steps
models/      checkpoints (state dicts for jammer.forecast.build(name)) and stats.npz
audio/       MP3s of the test and case splits (case tracks are CC BY-NC-ND: private use only)
shards/      tar files of tracks/ and audio/, listed with sha256 in manifest.json
"""


def sha256(path):
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def best_run(models):
    runs = [json.load(open(f"/data/runs/{m}_s{s}/log.json")) for m in models for s in (0, 1, 2)
            if os.path.exists(f"/data/runs/{m}_s{s}/log.json")]
    r = min(runs, key=lambda r: r["best_val"])
    return r["model"], r["seed"], r["best_val"]


@app.function(image=image, volumes={"/data": vol}, gpu="T4", cpu=4, memory=40960, timeout=3 * 3600)
def export_remote(long_model=""):
    import shutil
    import tarfile

    import numpy as np
    import torch
    from jammer import forecast as F
    from jammer.pack import load_tracks
    from jammer.pooled import shift

    long_name, long_seed, _ = best_run([long_model] if long_model else ["A-long", "L-long"])
    _, short_seed, _ = best_run(["A-short"])
    shutil.rmtree(X, ignore_errors=True)
    for d in ("tracks/case", "audio/case", "models", "shards"):
        os.makedirs(f"{X}/{d}", exist_ok=True)
    tracks = load_tracks("/data/pack", long_name.startswith("L"))
    n_ac = tracks[0]["x"]["ac"].shape[1]
    models, name_of = {}, {"long": long_name, "short": "A-short"}
    for key, name, seed in (("long", long_name, long_seed), ("short", "A-short", short_seed)):
        kw = json.load(open(f"/data/runs/{name}_s{seed}/log.json"))["kw"]
        m = F.build(name, n_ac, **kw).cuda().eval()
        m.load_state_dict(torch.load(f"/data/runs/{name}_s{seed}/ckpt.pt"))
        models[key] = m
        shutil.copy(f"/data/runs/{name}_s{seed}/ckpt.pt", f"{X}/models/{name}_s{seed}.pt")
    shutil.copy("/data/pack/stats.npz", f"{X}/models/stats.npz")
    json.dump({"long": f"{long_name}_s{long_seed}", "short": f"A-short_s{short_seed}", "n_ac": n_ac,
               "long_kw": json.load(open(f"/data/runs/{long_name}_s{long_seed}/log.json"))["kw"],
               "windows": F.WINDOWS, "build": "jammer.forecast.build(name, **long_kw)"}, open(f"{X}/models/models.json", "w"))
    corpus = {str(x["id"]): x for x in json.load(open("/data/corpus.json"))["tracks"]}
    index = []
    for t in tracks:
        name = t["name"]
        raw = np.load(f"/data/feat5/{name}.npz")
        lab = np.load(f"/data/labels/{name}.npz")
        out = {"d": shift(t["dz"]), "rms_db": shift(raw["rms_db"]), "nll": shift(raw["nll"].sum(1)),
               "entropy": shift(raw["entropy"].sum(1)), "label_drops": lab["drops"],
               "label_build": shift(lab["build"]), "label_repeat_pairs": lab["pairs"]}
        for key, m in models.items():
            x = {k: torch.from_numpy(v)[None].cuda() for k, v in t["x"].items() if k == "ac" or name_of[key].startswith("L")}
            with torch.autocast("cuda", dtype=torch.float16, enabled=key == "long"):
                mu, logvar, logit, z = F.predict(m, x)
            out[f"{key}_mu"] = mu[0].float().cpu().numpy().astype(np.float16)
            out[f"{key}_logvar"] = logvar[0].float().cpu().numpy().astype(np.float16)
            out[f"{key}_pdrop"] = torch.sigmoid(logit[0].float()).cpu().numpy().astype(np.float16)
            if key == "long":
                out["long_hidden"] = z[0].float().cpu().numpy().astype(np.float16)
        np.savez(f"{X}/tracks/{name}.npz", **out)
        c = corpus.get(name, {})
        index.append({"name": name, "split": t["split"], "jamendo_id": c.get("id"), "artist": c.get("artist", ""),
                      "title": c.get("title", ""), "licence": c.get("licence", "CC BY-NC-ND (see docs/e0-tracks.md)"),
                      "duration": t["n"] / 5, "steps": t["n"], "drops": len(t["drops"])})
        if t["split"] in ("test", "case"):
            shutil.copy(f"/data/audio/{name}.mp3", f"{X}/audio/{name}.mp3")
    json.dump(index, open(f"{X}/index.json", "w"))
    open(f"{X}/README.md", "w").write(README)

    shards = []
    for kind in ("tracks", "audio"):
        files = sorted(os.path.join(r, f) for r, _, fs in os.walk(f"{X}/{kind}") for f in fs)
        group, size, k = [], 0, 0
        for f in files + [None]:
            if f is None or (group and size + os.path.getsize(f) > SHARD - (1 << 20)):
                path = f"{X}/shards/{kind}-{k:03d}.tar"
                with tarfile.open(path, "w") as tar:
                    for g in group:
                        tar.add(g, arcname=os.path.relpath(g, X))
                shards.append({"path": os.path.relpath(path, X), "files": len(group)})
                group, size, k = [], 0, k + 1
            if f:
                group.append(f)
                size += os.path.getsize(f)
    listed = shards + [{"path": p} for p in ["index.json", "README.md"] + sorted("models/" + f for f in os.listdir(f"{X}/models"))]
    for e in listed:
        e["bytes"] = os.path.getsize(f"{X}/{e['path']}")
        e["sha256"] = sha256(f"{X}/{e['path']}")
    manifest = {"long_model": f"{long_name}_s{long_seed}", "short_model": f"A-short_s{short_seed}",
                "tracks": len(index), "files": listed}
    json.dump(manifest, open(f"{X}/manifest.json", "w"), indent=1)
    if not os.path.exists(TOKEN_FILE):
        import secrets

        open(TOKEN_FILE, "w").write(secrets.token_urlsafe(36))
    vol.commit()
    return manifest, open(TOKEN_FILE).read().strip()


FAST_COLUMNS = ["band0", "band1", "band2", "band3", "band4", "band5", "band6", "band7", "flux",
                "rms_db", "lowband_db", "log_centroid", "nll", "entropy"]
FAST_NOTE = ("fast/<name>.npy: float16 [T50, 14] at 50 Hz, row f = EnCodec frame f (audio [f/50, (f+1)/50) s). "
             "Columns 0-8 are the descriptor d z-scored with the 5 Hz train statistics (flux not pooled); the rest are raw. "
             "NOT shifted: the acoustic columns use audio up to the end of frame f; nll and entropy depend on audio up to "
             "about 120 ms after the frame start (tokeniser lookahead + delay pattern), so delay them by 6 frames for causal use.")


def make_shards(kind):
    import tarfile

    files = sorted(os.path.join(r, f) for r, _, fs in os.walk(f"{X}/{kind}") for f in fs)
    shards, group, size, k = [], [], 0, 0
    for f in files + [None]:
        if f is None or (group and size + os.path.getsize(f) > SHARD - (1 << 20)):
            path = f"{X}/shards/{kind}-{k:03d}.tar"
            with tarfile.open(path, "w") as tar:
                for g in group:
                    tar.add(g, arcname=os.path.relpath(g, X))
            shards.append({"path": os.path.relpath(path, X), "files": len(group)})
            group, size, k = [], 0, k + 1
        if f:
            group.append(f)
            size += os.path.getsize(f)
    return shards


@app.function(image=image, volumes={"/data": vol}, cpu=8, memory=8192, timeout=2 * 3600)
def export_fast():
    """Adds the 50 Hz arrays (own shards) and audio URLs to an existing export."""
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    from jammer.analysis import centroid
    from jammer.pooled import FLOOR_DB

    st = np.load("/data/pack/stats.npz")
    index = json.load(open(f"{X}/index.json"))
    index = index["tracks"] if isinstance(index, dict) else index
    os.makedirs(f"{X}/fast/case", exist_ok=True)

    def one(t):
        d = np.load(f"/data/feat50/{t['name']}.npz")
        logmel = np.maximum(d["logmel"].astype(np.float32), FLOOR_DB)
        desc = np.concatenate([logmel.reshape(len(logmel), 8, 8).mean(2), d["flux"][:, None]], 1)
        fast = np.concatenate([(desc - st["d_mean"]) / st["d_std"], 20 * np.log10(d["rms"] + 1e-5)[:, None],
                               np.maximum(d["lowband"], FLOOR_DB)[:, None], np.log(centroid(logmel) + 1.0)[:, None],
                               d["nll"].sum(1)[:, None], d["entropy"].sum(1)[:, None]], 1)
        np.save(f"{X}/fast/{t['name']}.npy", fast.astype(np.float16))

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, index))
    for t in index:
        if t.get("jamendo_id"):
            t["audio_url"] = f"https://prod-1.storage.jamendo.com/?trackid={t['jamendo_id']}&format=mp32"
    json.dump({"fast_columns": FAST_COLUMNS, "fast_note": FAST_NOTE, "tracks": index}, open(f"{X}/index.json", "w"))
    readme = open(f"{X}/README.md").read().split("\nfast/")[0].rstrip() + "\n\nfast/<name>.npy (shards/fast-*.tar)\n  " + FAST_NOTE + \
        "\nindex.json is now {fast_columns, fast_note, tracks: [...]}; tracks[i].audio_url is the Jamendo MP3 (case tracks: see docs/e0-tracks.md).\n"
    open(f"{X}/README.md", "w").write(readme)
    man = json.load(open(f"{X}/manifest.json"))
    keep = [f for f in man["files"] if not f["path"].startswith("shards/fast-") and f["path"] not in ("index.json", "README.md")]
    new = make_shards("fast") + [{"path": "index.json"}, {"path": "README.md"}]
    for e in new:
        e["bytes"] = os.path.getsize(f"{X}/{e['path']}")
        e["sha256"] = sha256(f"{X}/{e['path']}")
    man["files"] = keep + new
    json.dump(man, open(f"{X}/manifest.json", "w"), indent=1)
    vol.commit()
    return man


@app.function(image=web_image, volumes={"/data": vol}, scaledown_window=120, max_containers=2, timeout=600)
@modal.asgi_app()
def files():
    """GET /<path under export/> with ?token=... or header x-token. Range requests supported."""
    import hmac

    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import FileResponse

    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    token = open(TOKEN_FILE).read().strip()

    @api.get("/{path:path}")
    def get(path: str, request: Request):
        tok = request.query_params.get("token") or request.headers.get("x-token") or ""
        if not hmac.compare_digest(tok, token):
            raise HTTPException(403)
        root = os.path.realpath(X)  # the volume mount may be a symlink
        full = os.path.realpath(os.path.join(root, path or "manifest.json"))
        if not full.startswith(root + "/") or not os.path.isfile(full):
            raise HTTPException(404)
        return FileResponse(full)

    return api


@app.local_entrypoint()
def main(long_model: str = ""):
    m, token = export_remote.remote(long_model)
    os.makedirs("out/e1e2", exist_ok=True)
    json.dump(m, open("out/e1e2/manifest.json", "w"), indent=1)
    open("out/e1e2/token.txt", "w").write(token)  # out/ is git-ignored
    print(json.dumps(m, indent=1)[:3000])


@app.function(image=web_image.pip_install("requests"), volumes={"/data": vol}, timeout=900)
def selftest(url):
    """Exercise the deployed endpoint from inside Modal."""
    import hashlib

    import requests

    tok = open(TOKEN_FILE).read().strip()
    man = json.load(open(f"{X}/manifest.json"))
    small = min((f for f in man["files"] if f["path"].startswith("shards/")), key=lambda f: f["bytes"])
    out = {"no_token": requests.get(f"{url}/manifest.json").status_code,
           "bad_token": requests.get(f"{url}/manifest.json", params={"token": "x"}).status_code,
           "manifest_via_header": requests.get(f"{url}/manifest.json", headers={"x-token": tok}).json().get("tracks"),
           "outside_export": requests.get(f"{url}/%2e%2e/export_token.txt", params={"token": tok}).status_code}
    r = requests.get(f"{url}/{small['path']}", params={"token": tok}, headers={"Range": "bytes=1000000-1999999"})
    full = requests.get(f"{url}/{small['path']}", params={"token": tok}).content
    out["range_status"], out["range_header"] = r.status_code, r.headers.get("content-range")
    out["range_matches"] = r.content == full[1000000:2000000]
    out["sha256_matches"] = hashlib.sha256(full).hexdigest() == small["sha256"]
    r = requests.get(f"{url}/shards/tracks-000.tar", params={"token": tok}, headers={"Range": "bytes=0-1048575"})
    out["big_range"] = (r.status_code, len(r.content), r.headers.get("content-range"))
    return out


@app.local_entrypoint()
def test(url: str):
    print(selftest.remote(url))


@app.local_entrypoint()
def fast():
    m = export_fast.remote()
    json.dump(m, open("out/e1e2/manifest.json", "w"), indent=1)
    for f in m["files"]:
        print(f["path"], f["bytes"], f["sha256"])
