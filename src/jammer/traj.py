"""Convert a body trajectory ``.npz`` (docs/e3-body.md) to the viewer format.

Writes ``<out>.json`` (header), ``<out>.bin`` (little-endian float32:
``q`` row-major ``[T, D]``, then each aux track ``[T]`` in header order) and
refreshes ``index.json``, the list of trajectories the viewer offers.

    python -m jammer.traj traj.npz -o viewer/data/<name> \
        --audio data/audio/<name>.mp3 --drops data/signals/<name>.drops.json
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def convert(
    npz: Path,
    out: Path,
    audio: Path | None = None,
    drops: Path | None = None,
    drop_times: list[float] | None = None,
) -> dict:
    d = np.load(npz, allow_pickle=False)
    q = np.asarray(d["q"], dtype="<f4")
    if q.ndim != 2:
        raise ValueError(f"q must be [T, D], got {q.shape}")
    if not np.isfinite(q).all():
        raise ValueError("q contains non-finite values")
    T, D = q.shape
    aux_names = sorted(k[4:] for k in d.files if k.startswith("aux_"))
    aux = []
    for a in aux_names:
        x = np.asarray(d[f"aux_{a}"], dtype="<f4").reshape(-1)
        if len(x) != T:
            raise ValueError(f"aux_{a} has length {len(x)}, expected {T}")
        aux.append(np.nan_to_num(x))
    name = str(d["name"]) if "name" in d.files else out.name
    header = {
        "name": name,
        "fps": float(d["fps"]) if "fps" in d.files else 50.0,
        "frames": T,
        "dim": D,
        "aux": aux_names,
        "bin": out.name + ".bin",
    }
    # Visuals are delayed by this much so that sound and motion line up.
    if "audio_lag_s" in d.files:
        header["audio_lag_s"] = float(d["audio_lag_s"])
    out.parent.mkdir(parents=True, exist_ok=True)
    if audio is not None:
        dst = out.parent / (out.name + audio.suffix)
        if dst.resolve() != audio.resolve():
            shutil.copyfile(audio, dst)
        header["audio"] = dst.name
    if drops is not None:
        header["drops"] = [float(x) for x in json.loads(drops.read_text())["drops_s"]]
    if drop_times:
        header["drops"] = [float(x) for x in drop_times]
    with open(out.with_name(out.name + ".bin"), "wb") as f:
        f.write(q.tobytes())
        for x in aux:
            f.write(x.tobytes())
    out.with_name(out.name + ".json").write_text(json.dumps(header, indent=1))
    # Keep the viewer's track list in step with the directory contents.
    names = sorted(
        p.stem for p in out.parent.glob("*.json") if p.name != "index.json" and p.with_suffix(".bin").exists()
    )
    (out.parent / "index.json").write_text(json.dumps(names))
    return header


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("npz", type=Path)
    ap.add_argument("-o", "--out", type=Path, required=True, help="output path stem")
    ap.add_argument("--audio", type=Path, help="audio file to copy next to the output")
    ap.add_argument("--drops", type=Path, help="drops json (drawn as marks on the scrub bar)")
    ap.add_argument("--drop-times", help="comma-separated drop times in seconds (scrub-bar marks only)")
    args = ap.parse_args()
    times = [float(x) for x in args.drop_times.split(",")] if args.drop_times else None
    h = convert(args.npz, args.out, args.audio, args.drops, times)
    print(f"{args.out}.json: {h['frames']} frames x {h['dim']} @ {h['fps']} fps, aux={h['aux']}")


if __name__ == "__main__":
    main()
