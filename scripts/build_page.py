"""Build one self-contained HTML page for a trajectory: renderer, trajectory
and audio all inline, no external requests.

    python scripts/build_page.py lunacy_pilot --title "..." \
        --credit "<title> — <artist>, <licence>, <source url>" \
        -o out/e3/page/lunacy_pilot.html [--caption "..."] [--from S --to S]

The stem names viewer/data/<stem>.json (as written by jammer.traj). Audio is
embedded as is when the page stays under the size budget and no trim is
asked for; otherwise it is re-encoded with ffmpeg (96 kbps, then 64 kbps mono).
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VIEWER = ROOT / "viewer"
BUDGET = 14 * 1000 * 1000
KEEP_AUX = ("tension",)  # the only aux track the renderer reads


def load_traj(stem: Path) -> tuple[dict, np.ndarray, dict[str, np.ndarray]]:
    header = json.loads(stem.with_name(stem.name + ".json").read_text())
    raw = np.fromfile(stem.with_name(header.get("bin", stem.name + ".bin")), dtype="<f4")
    T, D = header["frames"], header["dim"]
    q = raw[: T * D].reshape(T, D)
    aux = {a: raw[T * D + i * T : T * D + (i + 1) * T] for i, a in enumerate(header.get("aux", []))}
    return header, q, aux


def encode_audio(src: Path, start: float | None, end: float | None, bitrate: str, mono: bool) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / "a.mp3"
        cmd = ["ffmpeg", "-y", "-loglevel", "error"]
        if start is not None:
            cmd += ["-ss", f"{start:.3f}"]
        if end is not None:
            cmd += ["-to", f"{end:.3f}"]
        cmd += ["-i", str(src), "-vn", "-map_metadata", "-1", "-c:a", "libmp3lame", "-b:a", bitrate]
        if mono:
            cmd += ["-ac", "1"]
        subprocess.run(cmd + [str(dst)], check=True)
        return dst.read_bytes()


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def build(
    stem: Path,
    title: str,
    credit: str,
    caption: str = "",
    start: float | None = None,
    end: float | None = None,
) -> str:
    header, q, aux = load_traj(stem)
    fps = header["fps"]
    a = 0 if start is None else int(round(start * fps))
    b = len(q) if end is None else min(len(q), int(round(end * fps)))
    if not 0 <= a < b:
        raise SystemExit(f"empty range: frames {a}..{b}")
    names = [n for n in header.get("aux", []) if n in KEEP_AUX]
    payload = q[a:b].astype("<f4").tobytes() + b"".join(aux[n][a:b].astype("<f4").tobytes() for n in names)
    meta = {"name": header["name"], "fps": fps, "frames": b - a, "dim": header["dim"], "aux": names}
    if "audio_lag_s" in header:
        meta["audio_lag_s"] = header["audio_lag_s"]

    audio_b64, mime = "", "audio/mpeg"
    if header.get("audio"):
        src = stem.with_name(header["audio"])
        trimmed = a > 0 or b < len(q)
        t0, t1 = (a / fps, b / fps) if trimmed else (None, None)
        fixed = len(payload) * 4 // 3 + 80_000
        data = None
        if not trimmed and src.suffix == ".mp3" and fixed + src.stat().st_size * 4 // 3 < BUDGET:
            data = src.read_bytes()
        else:
            for bitrate, mono in (("96k", False), ("64k", True), ("48k", True)):
                data = encode_audio(src, t0, t1, bitrate, mono)
                if fixed + len(data) * 4 // 3 < BUDGET:
                    break
        audio_b64 = b64(data)

    page = (VIEWER / "page.html").read_text()
    # </script> inside inlined code would end the element early
    js = lambda p: (VIEWER / p).read_text().replace("</script", "<\\/script")
    fields = {
        "__TITLE__": html.escape(title),
        "__CAPTION__": html.escape(caption),
        "__CREDIT__": html.escape(credit),
        "__META__": json.dumps(meta).replace("</", "<\\/"),
        "__AUDIO_MIME__": mime,
        "__BODY_JS__": js("body.js"),
        "__PAGE_JS__": js("page.js"),
        "__TRAJ_B64__": b64(payload),
        "__AUDIO_B64__": audio_b64,
    }
    # single pass, so text substituted in is never itself scanned for markers
    import re

    return re.sub("|".join(map(re.escape, fields)), lambda m: fields[m.group(0)], page)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stem", help="trajectory stem under viewer/data, or a path stem")
    ap.add_argument("--title", required=True)
    ap.add_argument("--credit", required=True, help='"<title> — <artist>, <licence>, <source url>"')
    ap.add_argument("--caption", default="", help="one line shown above the credit")
    ap.add_argument("--from", dest="start", type=float, help="trim start, seconds")
    ap.add_argument("--to", dest="end", type=float, help="trim end, seconds")
    ap.add_argument("-o", "--out", type=Path, required=True)
    args = ap.parse_args()
    stem = Path(args.stem)
    if not stem.with_name(stem.name + ".json").exists():
        stem = VIEWER / "data" / args.stem
    out = build(stem, args.title, args.credit, args.caption, args.start, args.end)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(out)
    size = args.out.stat().st_size
    print(f"{args.out}: {size / 1e6:.2f} MB")
    if size > BUDGET:
        raise SystemExit(f"page is over the {BUDGET / 1e6:.0f} MB budget")


if __name__ == "__main__":
    main()
