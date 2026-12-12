"""Stage 3: pack the features and train the four forecasting models.

    modal run cloud/train.py::pack
    modal run --detach cloud/train.py::sweep         # schedule length per model, seed 0, judged on val
    modal run --detach cloud/train.py::main          # 4 models x 3 seeds at the chosen lengths
Each run writes runs/<tag>/{ckpt.pt, log.json, pred.npz}; tag = <model>_s<seed> for the final runs."""

import json
import os

import modal

app = modal.App("jammer-train")
vol = modal.Volume.from_name("jammer-data")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.5.1", "numpy", "scipy", "librosa")
    .add_local_dir("src/jammer", "/root/jammer")
)
PACK = "/data/pack"
CROP, BATCH = 1024, 32
EPOCHS = {"A-short": 48, "L-short": 16, "A-long": 8, "L-long": 8}  # chosen on val, see `sweep`
LONG_KW = {"raw": True}  # state + raw inputs: val 0.477 vs 0.486 without (A-long, seed 0, 8 epochs)
LR = {"A-short": 1e-3, "L-short": 1e-3, "A-long": 3e-4, "L-long": 3e-4}


@app.function(image=image, volumes={"/data": vol}, timeout=3600, cpu=4, memory=16384)
def pack_remote():
    """One array per feature over all tracks, plus train-split statistics."""
    import numpy as np
    from jammer import corpus as C, forecast as F

    corpus = json.load(open("/data/corpus.json"))
    rows = C.split_by_artist(corpus["tracks"])
    tracks = [(str(x["id"]), x["split"]) for x in sorted(rows, key=lambda x: x["id"])]
    tracks += [("case/" + f[:-4], "case") for f in corpus["case"]]
    tracks = [(n, s) for n, s in tracks if os.path.exists(f"/data/feat5/{n}.npz") and os.path.exists(f"/data/labels/{n}.npz")]
    lens = [len(np.load(f"/data/feat5/{n}.npz")["rms_db"]) for n, _ in tracks]
    N = sum(lens)
    os.makedirs(PACK, exist_ok=True)
    ac = np.zeros((N, 69), np.float32)
    lm = np.zeros((N, 8), np.float32)
    h = np.lib.format.open_memmap(f"{PACK}/h.npy", "w+", np.float16, (N, 2048))
    index, off = [], 0
    hs, hss, hn = np.zeros(2048), np.zeros(2048), 0
    for (name, split), n in zip(tracks, lens):
        d = np.load(f"/data/feat5/{name}.npz")
        lab = np.load(f"/data/labels/{name}.npz")
        ac[off : off + n] = F.acoustic(d)
        lm[off : off + n] = np.concatenate([d["nll"], d["entropy"]], 1)
        hh = np.concatenate([d["h_mid"], d["h_last"]], 1)
        h[off : off + n] = hh
        if split == "train":
            hf = hh.astype(np.float64)
            hs += hf.sum(0)
            hss += (hf**2).sum(0)
            hn += n
        index.append({"name": name, "split": split, "n": n, "off": off, "drops": [float(x) for x in lab["drops"]]})
        off += n
    h.flush()
    tr = np.concatenate([np.arange(t["off"], t["off"] + t["n"]) for t in index if t["split"] == "train"])
    desc = np.concatenate([ac[:, :64].reshape(N, 8, 8).mean(2), ac[:, 66:67]], 1)
    hm = hs / hn
    np.savez(f"{PACK}/stats.npz", ac_mean=ac[tr].mean(0), ac_std=ac[tr].std(0) + 1e-6, lm_mean=lm[tr].mean(0),
             lm_std=lm[tr].std(0) + 1e-6, d_mean=desc[tr].mean(0), d_std=desc[tr].std(0) + 1e-6,
             h_mean=hm.astype(np.float32), h_std=(np.sqrt(np.maximum(hss / hn - hm**2, 0)) + 1e-6).astype(np.float32))
    np.save(f"{PACK}/ac.npy", ac)
    np.save(f"{PACK}/lm.npy", lm)
    json.dump(index, open(f"{PACK}/index.json", "w"))
    vol.commit()
    from collections import Counter
    return dict(Counter(t["split"] for t in index)), N


@app.function(image=image, volumes={"/data": vol}, timeout=1800, memory=4096)
def check_pack():
    """Fraction of all-zero hidden-state rows in each twentieth of the pack
    (a complete pack has none)."""
    import numpy as np

    h = np.load(f"{PACK}/h.npy", mmap_mode="r")
    edges = np.linspace(0, len(h), 21).astype(int)
    return len(h), [float((np.abs(h[a:b:50]).max(1) == 0).mean()) for a, b in zip(edges[:-1], edges[1:])]


@app.function(image=image, volumes={"/data": vol}, timeout=3600, cpu=4, memory=8192)
def pack_grid():
    """grid.npy [N, 19] aligned with the pack, and per-track grid quality
    plus the bar positions of the labelled drops (grid_meta.json)."""
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    from jammer import grid as G

    index = json.load(open(f"{PACK}/index.json"))
    ac = np.load(f"{PACK}/ac.npy", mmap_mode="r")
    out = np.zeros((len(ac), G.N_GRID), np.float32)

    def one(t):
        path = f"/data/grid/{t['name']}.npz"
        if not os.path.exists(path):
            return t["name"], {"clean": False, "missing": True}
        d = np.load(path)
        f, info = G.features(d["beats"].astype(np.float64), d["downbeats"].astype(np.float64),
                             np.asarray(ac[t["off"] : t["off"] + t["n"], 65]))
        out[t["off"] : t["off"] + t["n"]] = f
        if info["clean"]:
            info["drop_bars"] = G.drop_phases(d["beats"].astype(np.float64), info["first"], t["drops"]).tolist()
        return t["name"], info

    with ThreadPoolExecutor(8) as ex:
        meta = dict(ex.map(one, index))
    np.save(f"{PACK}/grid.npy", out)
    json.dump(meta, open(f"{PACK}/grid_meta.json", "w"))
    vol.commit()
    split = {t["name"]: t["split"] for t in index}
    q = {k: np.percentile([m.get(k, 0) for m in meta.values()], [10, 25, 50, 75]).round(3).tolist()
         for k in ("stable", "phase_agree", "coverage", "tempo")}
    return q, {s: [sum(1 for n, m in meta.items() if split[n] == s and m["clean"]), sum(1 for n in meta if split[n] == s)]
            for s in ("train", "val", "test", "case")}


def crops(tracks, rng, lead):
    """One random crop of CROP steps per track, in shuffled batches. The
    first `lead` steps of a crop that does not start at the track start are
    masked out of the loss (short models: their summaries are truncated)."""
    import numpy as np
    import torch

    order = rng.permutation(len(tracks))
    for i in range(0, len(order), BATCH):
        b = [tracks[j] for j in order[i : i + BATCH]]
        offs = [int(rng.integers(0, max(t["n"] - CROP, 0) + 1)) for t in b]
        x = {k: np.zeros((len(b), CROP, b[0]["x"][k].shape[1]), b[0]["x"][k].dtype) for k in b[0]["x"]}
        y = np.zeros((len(b), CROP, 6, 9), np.float32)
        valid = np.zeros((len(b), CROP, 6), bool)
        drop = np.zeros((len(b), CROP, 6), np.float32)
        for r, (t, o) in enumerate(zip(b, offs)):
            n = min(CROP, t["n"] - o)
            for k in x:
                x[k][r, :n] = t["x"][k][o : o + n]
            y[r, :n], valid[r, :n], drop[r, :n] = t["y"][o : o + n], t["valid"][o : o + n], t["drop"][o : o + n]
            if o > 0:
                valid[r, :lead] = False
        yield tuple({k: torch.from_numpy(v).cuda() for k, v in u.items()} if isinstance(u, dict) else torch.from_numpy(u).cuda()
                     for u in (x, y, valid, drop))


def predict_tracks(model, tracks, amp):
    """Full-track outputs, one track at a time. Returns per-track
    (mu, logvar, logit, z) numpy arrays and the mean losses."""
    import numpy as np
    import torch
    from jammer import forecast as F

    model.eval()
    outs, tot, cnt = [], np.zeros(3), 0.0
    for t in tracks:
        x = {k: torch.from_numpy(v)[None].cuda() for k, v in t["x"].items()}
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            mu, logvar, logit, z = F.predict(model, x)
        y, valid, drop = (torch.from_numpy(t[k])[None].cuda() for k in ("y", "valid", "drop"))
        w = float(valid.sum())
        tot += w * np.array([float(v) for v in F.loss_fn(mu, logvar, logit, y, valid, drop)])
        cnt += w
        outs.append(tuple(u[0].float().cpu().numpy() for u in (mu, logvar, logit, z)))
    return outs, tot / max(cnt, 1)


def run_training(name, seed, epochs=0, tag="", kw=None):
    import time

    import numpy as np
    import torch
    from jammer import forecast as F
    from jammer.pack import load_tracks

    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    lm = name.startswith("L")
    amp = "long" in name
    base, suffix = name.split("+")[0], name[len(name.split("+")[0]):]
    tracks = load_tracks(PACK, lm, grid=name.endswith("+grid"))
    tr = [t for t in tracks if t["split"] == "train"]
    va = [t for t in tracks if t["split"] == "val"]
    print(name, seed, len(tr), "train tracks, loaded in", round(time.time() - t0), "s", flush=True)
    kw = (LONG_KW if kw is None else kw) if amp else {}
    model = F.build(name, **kw).cuda()
    if amp:  # the long model sits on the trained short model of the same seed
        model.short.load_state_dict(torch.load(f"/data/runs/{name[0]}-short{suffix}_s{seed}/ckpt.pt"))
    epochs = epochs or EPOCHS[base]
    steps = epochs * -(-len(tr) // BATCH)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR[base], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR[base], total_steps=steps, pct_start=0.05, anneal_strategy="cos")
    scaler = torch.amp.GradScaler(enabled=amp)
    lead = 20 if lm else 0  # the 4 s mean of the hidden state is truncated at a crop start
    _, v0 = predict_tracks(model, va, amp)
    print("val before training", v0.tolist(), flush=True)
    best, best_state, log = float(v0[0]), {k: p.detach().clone() for k, p in model.state_dict().items()}, []
    for ep in range(epochs):
        model.train()
        run, nb = np.zeros(3), 0
        for x, y, valid, drop in crops(tr, rng, lead):
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                mu, logvar, logit, _ = model(x)
            loss, g, b = F.loss_fn(mu, logvar, logit, y, valid, drop)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += [float(loss), float(g), float(b)]
            nb += 1
        _, v = predict_tracks(model, va, amp)
        log.append({"epoch": ep + 1, "train": (run / nb).tolist(), "val": v.tolist(), "s": time.time() - t0})
        print(log[-1], flush=True)
        if v[0] < best:
            best, best_state = v[0], {k: p.detach().clone() for k, p in model.state_dict().items()}
    model.load_state_dict(best_state)
    out = f"/data/runs/{tag or f'{name}_s{seed}'}"
    os.makedirs(out, exist_ok=True)
    torch.save(best_state, f"{out}/ckpt.pt")
    ev = [t for t in tracks if t["split"] in ("val", "test", "case")]
    outs, _ = predict_tracks(model, ev, amp)
    np.savez(f"{out}/pred.npz", names=np.array([t["name"] for t in ev]), n=np.array([t["n"] for t in ev]),
             mu=np.concatenate([o[0] for o in outs]).astype(np.float16),
             logvar=np.concatenate([o[1] for o in outs]).astype(np.float16),
             logit=np.concatenate([o[2] for o in outs]).astype(np.float16))
    res = {"model": name, "seed": seed, "tag": tag, "kw": kw, "val_before": float(v0[0]), "best_val": float(best), "best_epoch": min([{"epoch": 0, "val": v0}] + log, key=lambda l: l["val"][0])["epoch"], "epochs": epochs, "seconds": time.time() - t0,
           "params": sum(p.numel() for p in model.parameters()), "log": log}
    json.dump(res, open(f"{out}/log.json", "w"))
    vol.commit()
    return {k: v for k, v in res.items() if k != "log"}


@app.function(image=image, volumes={"/data": vol}, gpu="T4", cpu=4, memory=16384, timeout=2 * 3600)
def train(name, seed, epochs=0, tag="", kw=None):
    return run_training(name, seed, epochs, tag, kw)


@app.function(image=image, volumes={"/data": vol}, gpu="T4", cpu=4, memory=36864, timeout=2 * 3600)
def train_lm(name, seed, epochs=0, tag="", kw=None):
    return run_training(name, seed, epochs, tag, kw)


@app.function(image=image, volumes={"/data": vol}, timeout=6 * 3600)
def train_all(jobs):
    calls = [(train_lm if j[0].startswith("L") else train).spawn(*j) for j in jobs]
    out = []
    for c in calls:
        try:
            r = c.get()
            r["best_val"] = float(r["best_val"])
        except Exception as e:
            r = repr(e)
        print(r, flush=True)
        out.append(r)
    return out


@app.local_entrypoint()
def pack():
    print(pack_remote.remote())


@app.local_entrypoint()
def main(models: str = "A-short,L-short,A-long,L-long", seeds: str = "0,1,2", epochs: int = 0):
    for r in train_all.remote([(m, int(s), epochs, "", None) for m in models.split(",") for s in seeds.split(",")]):
        print(r)


@app.local_entrypoint()
def sweep(which: str = "short", models: str = "A-long,L-long"):
    """Seed-0 runs judged on val. short: schedule length of L-short.
    long: schedule length and inputs (state only, or state + raw inputs) of the
    context transformer; needs the final short runs of seed 0."""
    if which == "short":
        jobs = [("L-short", 0, e, f"sweep/L-short_e{e}", None) for e in (2, 4, 8, 16)]  # 0.503, 0.438, 0.409, 0.406
    else:
        jobs = [(m, 0, e, f"sweep/{m}_e{e}_raw{int(raw)}", {"raw": raw})
                for m in models.split(",") for e in (8,) for raw in (False, True)]
    for r in train_all.remote(jobs):
        print(r)


@app.local_entrypoint()
def grid():
    print(pack_grid.remote())


@app.local_entrypoint()
def check():
    print(check_pack.remote())
