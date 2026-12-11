"""python -m jammer.extract <audio> -o data/signals/<name>.npz"""

import argparse
import os
import time

import numpy as np

from . import signals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio")
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--window", type=int, default=1500, help="LM window in frames")
    p.add_argument("--hop", type=int, default=500, help="frames kept per window")
    p.add_argument("--layers", type=int, nargs="+", default=None, help="hidden layers to save (default: middle and last)")
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()

    t0 = time.time()
    model = signals.load_model(threads=a.threads)
    audio = signals.load_audio(a.audio)
    t1 = time.time()
    out = signals.extract(model, audio, a.window, a.hop, a.layers, progress=True)
    out["source"] = os.path.basename(a.audio)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez(a.out, **out)
    dur = len(audio) / signals.SR
    print(
        f"{a.audio}: {dur:.1f}s audio, load {t1 - t0:.1f}s, encode {out['seconds_encode']:.1f}s, "
        f"lm {out['seconds_lm']:.1f}s, total {time.time() - t0:.1f}s; "
        f"mean nll/codebook {out['nll'].mean(0).round(2)}, entropy {out['entropy'].mean(0).round(2)}"
    )


if __name__ == "__main__":
    main()
