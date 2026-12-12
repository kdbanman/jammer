"""Stage 6: body training (docs/e3-body.md) on Modal CPU containers.

    modal run cloud/body_train.py::smoke                   # 3-minute runs, steps/s for 1 / 2 / 4 threads
    modal deploy cloud/body_train.py && modal run cloud/body_train.py::launch   # the four 8 h runs, detached
    modal run cloud/body_train.py::status                  # last log line of each run
    modal run --detach cloud/body_train.py::evaluation     # corpus evaluation + rollouts -> export/body/

Each run reads the export from the volume (unpacked to local disk from the
tar shards), trains with `python -m jammer.train_body --resume`, and copies
log + checkpoints to runs/body/ on the volume at every checkpoint, so a
preempted or retried container continues at most 15 minutes back."""

import json
import os

import modal

app = modal.App("jammer-body")
vol = modal.Volume.from_name("jammer-data")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.5.1", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("numpy", "scipy", "librosa", "matplotlib", "soundfile")
    .add_local_dir("src/jammer", "/root/jammer")
)
EXPORT, LOCAL, RUNS = "/data/export", "/tmp/export", "/data/runs/body"
RUNS4 = [("long_s0", "long", 0), ("long_s1", "long", 1), ("none_s0", "none", 0), ("short_s0", "short", 0)]


def unpack():
    """Export -> local disk (sequential reads of a few big tars are much
    faster than thousands of small files from the volume)."""
    import shutil
    import tarfile

    if os.path.exists(f"{LOCAL}/index.json"):
        return
    os.makedirs(LOCAL, exist_ok=True)
    for f in sorted(os.listdir(f"{EXPORT}/shards")):
        if f.startswith(("tracks-", "fast-")):
            with tarfile.open(f"{EXPORT}/shards/{f}") as tar:
                tar.extractall(LOCAL)
    shutil.copy(f"{EXPORT}/index.json", f"{LOCAL}/index.json")


def sync(out, dest, tag):
    """Copy this run's log and checkpoints to the volume and commit."""
    import shutil

    os.makedirs(f"{dest}/ckpt", exist_ok=True)
    for rel in (f"{tag}.jsonl", f"ckpt/{tag}.pt", f"ckpt/{tag}_latest.pt"):
        if os.path.exists(f"{out}/{rel}"):
            shutil.copy(f"{out}/{rel}", f"{dest}/{rel}.part")
            os.replace(f"{dest}/{rel}.part", f"{dest}/{rel}")
    vol.commit()


def run_training(tag, slow, seed, minutes, threads, dest):
    import shutil
    import subprocess
    import time

    unpack()
    out = "/tmp/out"
    os.makedirs(f"{out}/ckpt", exist_ok=True)
    for rel in (f"{tag}.jsonl", f"ckpt/{tag}.pt", f"ckpt/{tag}_latest.pt"):  # a retry continues from the volume
        if os.path.exists(f"{dest}/{rel}") and not os.path.exists(f"{out}/{rel}"):
            shutil.copy(f"{dest}/{rel}", f"{out}/{rel}")
    cmd = ["python", "-m", "jammer.train_body", "--name", tag, "--data", LOCAL, "--slow", slow, "--seed", str(seed),
           "--minutes", str(minutes), "--effort", "0.08", "--ckpt-minutes", "15", "--threads", str(threads),
           "--out", out, "--resume"]
    print(" ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, cwd="/root")
    latest, seen = f"{out}/ckpt/{tag}_latest.pt", 0.0
    while p.poll() is None:
        time.sleep(20)
        m = os.path.getmtime(latest) if os.path.exists(latest) else 0.0
        if m > seen:
            seen = m
            sync(out, dest, tag)
    sync(out, dest, tag)
    if p.returncode:
        raise RuntimeError(f"train_body exited with {p.returncode}")
    return json.loads(open(f"{out}/{tag}.jsonl").read().strip().split("\n")[-1])


# Measured in `smoke` (long variant): 0.70 / 0.73 / 0.6 steps/s with 1 / 2 / 4 threads, so one thread.
@app.function(image=image, volumes={"/data": vol}, cpu=1.25, memory=4096, timeout=9 * 3600,
              retries=modal.Retries(max_retries=4, initial_delay=10.0, backoff_coefficient=1.0))
def train(tag, slow, seed, minutes=480.0, threads=1, dest=RUNS):
    return run_training(tag, slow, seed, minutes, threads, dest)


@app.function(image=image, volumes={"/data": vol}, cpu=4, memory=4096, timeout=3600)
def train4(tag, slow, seed, minutes, threads, dest):
    return run_training(tag, slow, seed, minutes, threads, dest)


@app.function(image=image, volumes={"/data": vol}, timeout=600)
def last_lines(dest=RUNS):
    out = {}
    for f in sorted(os.listdir(dest)) if os.path.isdir(dest) else []:
        if f.endswith(".jsonl"):
            lines = open(f"{dest}/{f}").read().strip().split("\n")
            out[f[:-6]] = {"lines": len(lines), "last": json.loads(lines[-1])}
    return out


ROLL_TRACKS = "blokone_the_storm,777650,1045800,436054,1051510"


@app.function(image=image, volumes={"/data": vol}, cpu=3, memory=10240, timeout=6 * 3600)
def evaluate(tag="full"):
    """Corpus evaluation of the four runs on the full test split, rollouts
    for long seed 0 and none, and everything copied to export/body/ so the
    file endpoint serves it."""
    import shutil
    import subprocess

    unpack()
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    ck = lambda t: f"{RUNS}/ckpt/{t}.pt"
    labels = {"long": "long_s0", "long1": "long_s1", "none": "none_s0", "short": "short_s0"}
    out = "/tmp/body"
    os.makedirs(out, exist_ok=True)
    base = ["python", "-m", "jammer.eval_body"]
    jobs = [base + ["corpus"] + [f"{k}={ck(v)}" for k, v in labels.items()] + ["--data", LOCAL, "--tag", tag, "-o", f"{out}/eval"]]
    for k in ("long", "none"):
        jobs.append(base + ["rollout", ck(labels[k]), "--data", LOCAL, "--tracks", ROLL_TRACKS, "-o", f"{out}/traj/{k}"])
    # the slow cache must exist before processes share it
    subprocess.run(["python", "-c", f"from jammer import bodydata as b; [b._slow_cache('{LOCAL}', v) for v in ('long', 'short')]"],
                   cwd="/root", env=env, check=True)
    procs = [subprocess.Popen(j, cwd="/root", env=env) for j in jobs]
    codes = [p.wait() for p in procs]
    for t in labels.values():
        os.makedirs(f"{out}/ckpt", exist_ok=True)
        os.makedirs(f"{out}/logs", exist_ok=True)
        shutil.copy(ck(t), f"{out}/ckpt/{t}.pt")
        shutil.copy(f"{RUNS}/{t}.jsonl", f"{out}/logs/{t}.jsonl")
    dest = f"{EXPORT}/body"
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(out, dest)
    files = sorted((os.path.relpath(os.path.join(r, f), EXPORT), os.path.getsize(os.path.join(r, f)))
                   for r, _, fs in os.walk(dest) for f in fs)
    json.dump([{"path": p, "bytes": n} for p, n in files], open(f"{dest}/files.json", "w"), indent=1)
    vol.commit()
    path = f"{out}/eval/eval_{tag}.json"
    return {"codes": codes, "files": files, "eval": json.load(open(path)) if os.path.exists(path) else None}


KEYS = ("step", "minutes", "steps_per_s", "nce_now", "nce_next", "acc_next", "test_next_top1", "u_sat")


@app.local_entrypoint()
def smoke():
    dest = "/data/runs/body_smoke"
    calls = [train.spawn("smoke_t1", "long", 0, 3.0, 1, dest), train.spawn("smoke_t2", "long", 0, 3.0, 2, dest),
             train4.spawn("smoke_t4", "long", 0, 3.0, 4, dest)]
    for c in calls:
        r = c.get()
        print({k: r.get(k) for k in KEYS})
    print(last_lines.remote(dest).keys())


@app.local_entrypoint()
def launch():
    f = modal.Function.from_name("jammer-body", "train")
    for tag, slow, seed in RUNS4:
        print(tag, f.spawn(tag, slow, seed).object_id)


@app.local_entrypoint()
def status():
    for k, v in last_lines.remote().items():
        print(k, v["lines"], {q: v["last"].get(q) for q in KEYS})


@app.local_entrypoint()
def evaluation():
    r = evaluate.remote()
    os.makedirs("out/e3", exist_ok=True)
    json.dump(r, open("out/e3/eval_full.json", "w"), indent=1)
    print(r["codes"])
    for p, n in r["files"]:
        print(p, n)
