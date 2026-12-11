"""python -m jammer.report out/e1e2/results.json -> markdown tables."""

import json
import sys

W = ["(0,1]", "(1,2]", "(2,4]", "(4,8]", "(8,16]", "(16,32]"]


def f(x, d=3, sign=False):
    s = f"{x['value']:+.{d}f}" if sign else f"{x['value']:.{d}f}"
    return f"{s} [{x['ci'][0]:.{d}f}, {x['ci'][1]:.{d}f}]"


def table(head, rows):
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(r) + " |")
    print()


def main(path):
    r = json.load(open(path))
    ms = [m for m in r["r2"] if m != "diff"]
    print(f"test: {r['n_tracks']} tracks, {r['n_drops']} drops in {r['tracks_with_drops']} tracks\n")
    print("R2 per window\n")
    table(["model"] + W + ["mean"], [[m] + [f(x) for x in r["r2"][m]["r2"]] for m in ms])
    table(["difference"] + W + ["mean"], [[k] + [f(x, sign=True) for x in v] for k, v in r["r2"]["diff"].items()])
    print("seed sd of mean R2:", {m: round(r["r2"][m]["seed_sd_avg"], 4) for m in ms}, "\n")
    for key in ("ap", "auroc"):
        print(f"drop {key} per window\n")
        table(["model"] + W, [[m] + [f(d[m][key]) for d in r["drops"]] for m in ms])
        table(["difference"] + W, [[k] + [f(d["diff"][k][key], sign=True) for d in r["drops"]] for k in r["drops"][0]["diff"]])
    print("base rate / positives:", [(round(d["base_rate"], 4), d["positives"]) for d in r["drops"]], "\n")
    c = r["conditional"]
    for key in ("steps", "segments_last2s", "segments_mean"):
        print(f"conditional: {key}: n={c[key]['n']}, positives={c[key]['positives']}\n")
        table(["model", "AUROC", "AP"], [[m, f(c[key][m]["auroc"]), f(c[key][m]["ap"])] for m in ms])
        table(["difference", "AUROC", "AP"], [[k, f(v["auroc"], sign=True), f(v["ap"], sign=True)] for k, v in c[key]["diff"].items()])
    tm = r["timing"]
    print(f"timing sharpness in the 8 s before drops: {tm['n_steps']} steps\n")
    table(["model", "log q(true window)", "expected abs error (s)"],
          [[m, f(tm[m]["loglik"]), f(tm[m]["abs_err_s"], 2)] for m in ["prior"] + ms])
    table(["difference", "log q", "abs error (s)"], [[k, f(v["loglik"], sign=True), f(v["abs_err_s"], 2, True)] for k, v in tm["diff"].items()])
    if "drop_phase" in r:
        print("drop phase (data fact):", json.dumps(r["drop_phase"], indent=1), "\n")
    if "aligned" in r:
        al = r["aligned"]
        t = al["t"]
        at = [-20, -16, -12, -10, -8, -6, -4, -2, -1, 0, 2]
        for key in ("p(4,8]", "p(2,4]", "p8", "magnitude", "logvar"):
            print(f"drop-aligned {key} (mean over {al['n_drops']} drops)\n")
            table(["model"] + [f"{a:+d} s" for a in at], [[m] + [f"{al[m][key]['mean'][t.index(float(a))]:.3f}" for a in at] for m in ms])
    rp = r["repetition"]
    print(f"repetition: {rp['pairs']} pairs in {rp['tracks']} tracks; rms true difference {rp.get('target_rms_diff', 0):.3f}\n")
    keys = ["r2_occ1", "r2_occ2", "r2_occ2_minus_occ1", "forecast_rms_diff", "cos_with_true_diff"]
    table(["model"] + keys, [[m] + [f(rp[m][k], sign=k.endswith("occ1") and "minus" in k) for k in keys] for m in ms])
    table(["difference", "r2_gain", "forecast_rms_diff", "cos_with_true_diff"],
          [[k] + [f(v[q], sign=True) for q in ("r2_gain", "forecast_rms_diff", "cos_with_true_diff")] for k, v in rp["diff"].items()])
    print("training\n")
    table(["run", "params", "epochs", "best val loss", "minutes"],
          [[k, str(v["params"]), str(v["epochs"]), f"{v['best_val']:.4f}", f"{v['seconds'] / 60:.1f}"] for k, v in r.get("training", {}).items()])


if __name__ == "__main__":
    main(sys.argv[1])
