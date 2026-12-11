"""Test-split evaluation for E1/E2. Everything is bootstrapped over tracks.

`tracks`: list of dicts from pack.load_tracks plus "build" (the causal build
mask as available at each forecast step) and "pairs" (repeat pairs).
`preds[model][seed][i]` = (mu[T, 6, 9], logvar[T, 6, 9], logit[T, 6]) for
track i."""

import numpy as np

from .forecast import WINDOWS
from .labels import segments
from .pooled import RATE

MODELS = ["A-short", "L-short", "A-long", "L-long"]
PAIRS = [("L-short", "A-short"), ("A-long", "A-short"), ("L-long", "A-long"), ("L-long", "A-short")]
NEAR = 4  # windows up to 8 s


def sigmoid(x):
    return 1 / (1 + np.exp(-x.astype(np.float32)))


def weights(n, B=1000, seed=0):
    return np.random.default_rng(seed).multinomial(n, np.ones(n) / n, size=B).astype(np.float32)


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def summarise(point, boot):
    return {"value": float(point), "ci": ci(boot)}


def p_within(logit, k=NEAR):
    """P(a drop in the first k windows) from per-window logits."""
    return 1 - np.prod(1 - sigmoid(logit[..., :k]), -1)


# 1. forecast accuracy ------------------------------------------------------

def r2(tracks, preds, W):
    n = len(tracks)
    ss0 = np.array([[(t["y"][t["valid"][:, w], w] ** 2).sum() for w in range(6)] for t in tracks])
    out, boots = {}, {}
    for m in preds:
        sse = np.zeros((len(preds[m]), n, 6))
        for s, runs in enumerate(preds[m]):
            for i, (t, (mu, _, _)) in enumerate(zip(tracks, runs)):
                for w in range(6):
                    v = t["valid"][:, w]
                    sse[s, i, w] = ((t["y"][v, w] - mu[v, w]) ** 2).sum()
        per_seed = 1 - sse.sum(1) / ss0.sum(0)  # [seeds, 6]
        b = 1 - (W @ sse.mean(0)) / (W @ ss0)  # [B, 6]
        boots[m] = np.c_[b, b.mean(1)]
        pt = np.r_[per_seed.mean(0), per_seed.mean()]
        out[m] = {"r2": [summarise(pt[k], boots[m][:, k]) for k in range(7)],
                  "seed_sd_avg": float(per_seed.mean(1).std())}
    out["diff"] = {f"{a} - {b}": [{**summarise(out[a]["r2"][k]["value"] - out[b]["r2"][k]["value"], boots[a][:, k] - boots[b][:, k]),
                                   "p_gt0": float((boots[a][:, k] > boots[b][:, k]).mean())} for k in range(7)]
                   for a, b in PAIRS if a in preds and b in preds}
    return out


# 2. ranking metrics ----------------------------------------------------------

def rank_boot(score, label, tix, W):
    """AUROC and average precision, with track-bootstrap replicates."""
    o = np.argsort(-score, kind="stable")
    l, g = label[o].astype(np.float32), tix[o]

    def one(w):
        wp, wn = w * l, w * (1 - l)
        P, N = wp.sum(dtype=np.float64), wn.sum(dtype=np.float64)
        if P == 0 or N == 0:
            return np.nan, np.nan
        ctp, cfp = np.cumsum(wp, dtype=np.float64), np.cumsum(wn, dtype=np.float64)
        return float((wn * ctp).sum() / (P * N)), float((wp * ctp / np.maximum(ctp + cfp, 1e-9)).sum() / P)

    pt = one(np.ones(len(l), np.float32))
    return np.array(pt), np.array([one(w[g]) for w in W])


def rank_table(scores, label, tix, W):
    """scores[model] = list over seeds of score arrays. Seed-mean AUROC / AP
    with CIs and paired differences."""
    pts, boots = {}, {}
    for m, runs in scores.items():
        r = [rank_boot(s, label, tix, W) for s in runs]
        pts[m] = np.mean([x[0] for x in r], 0)
        boots[m] = np.nanmean([x[1] for x in r], 0)
    out = {m: {"auroc": summarise(pts[m][0], boots[m][:, 0]), "ap": summarise(pts[m][1], boots[m][:, 1])} for m in scores}
    out["n"], out["positives"], out["base_rate"] = int(len(label)), int(label.sum()), float(label.mean()) if len(label) else 0.0
    out["diff"] = {f"{a} - {b}": {"auroc": {**summarise(pts[a][0] - pts[b][0], boots[a][:, 0] - boots[b][:, 0]),
                                            "p_gt0": float((boots[a][:, 0] > boots[b][:, 0]).mean())},
                                  "ap": {**summarise(pts[a][1] - pts[b][1], boots[a][:, 1] - boots[b][:, 1]),
                                         "p_gt0": float((boots[a][:, 1] > boots[b][:, 1]).mean())}}
                   for a, b in PAIRS if a in scores and b in scores}
    return out


def drops(tracks, preds, W):
    tix = np.concatenate([np.full(t["n"], i) for i, t in enumerate(tracks)])
    out = []
    for w in range(6):
        v = np.concatenate([t["valid"][:, w] for t in tracks])
        lab = np.concatenate([t["drop"][:, w] for t in tracks])[v]
        sc = {m: [np.concatenate([r[2][:, w] for r in runs]).astype(np.float32)[v] for runs in preds[m]] for m in preds}
        out.append(rank_table(sc, lab, tix[v], W))
    return out


# 3. conditional on the build detector ---------------------------------------

def conditional(tracks, preds, W):
    """(a) steps where the build detector fires: does a drop follow within
    8 s? (b) build segments: the last one before a drop vs ones with no drop
    within 8 s of their end, scored by the model's mean P(drop within 8 s)
    over the segment's last 2 s and over the whole segment."""
    tix, lab, idx = [], [], []
    seg = []  # (track, start, end, label)
    for i, t in enumerate(tracks):
        v = t["valid"][:, NEAR - 1] & t["build"]
        y = t["drop"][:, :NEAR].max(1)
        idx.append(v)
        tix.append(np.full(int(v.sum()), i))
        lab.append(y[v])
        segs = segments(t["build"])
        last = set()
        for d in t["drops"]:
            before = [k for k, (s, e) in enumerate(segs) if (s + 1) / RATE < d <= (e + 1) / RATE + 8]
            if before:
                last.add(before[-1])
        for k, (s, e) in enumerate(segs):
            resolves = any((s + 1) / RATE < d <= (e + 1) / RATE + 8 for d in t["drops"])
            if e + 8 * RATE >= t["n"] or s < 10:
                continue
            if k in last:
                seg.append((i, s, e, 1))
            elif not resolves:
                seg.append((i, s, e, 0))
    tix, lab = np.concatenate(tix), np.concatenate(lab)
    steps = rank_table({m: [np.concatenate([p_within(r[2])[v] for r, v in zip(runs, idx)]) for runs in preds[m]] for m in preds},
                       lab, tix, W)
    stix, slab = np.array([s[0] for s in seg]), np.array([s[3] for s in seg], np.float32)
    out = {"steps": steps}
    for key, f in (("segments_last2s", lambda p, s, e: p[max(e - 10, s) : e].mean()), ("segments_mean", lambda p, s, e: p[s:e].mean())):
        sc = {m: [np.array([f(p_within(runs[i][2]), s, e) for i, s, e, _ in seg], np.float32) for runs in preds[m]] for m in preds}
        out[key] = rank_table(sc, slab, stix, W)
    return out


# 4. drop-aligned curves -------------------------------------------------------

def aligned(tracks, preds, pre=30.0, post=10.0):
    """Mean and sem over test drops of each model's outputs (seed mean)."""
    k = np.arange(int(-pre * RATE), int(post * RATE) + 1)
    out = {"t": (k / RATE).tolist(), "n_drops": int(sum(len(t["drops"]) for t in tracks))}
    for m in preds:
        cur = {"p(2,4]": [], "p(4,8]": [], "p8": [], "magnitude": [], "logvar": []}
        for i, t in enumerate(tracks):
            mu = np.mean([r[i][0].astype(np.float32) for r in preds[m]], 0)
            lv = np.mean([r[i][1].astype(np.float32) for r in preds[m]], 0)
            p = np.mean([sigmoid(r[i][2]) for r in preds[m]], 0)
            p8 = np.mean([p_within(r[i][2]) for r in preds[m]], 0)
            sig = {"p(2,4]": p[:, 2], "p(4,8]": p[:, 3], "p8": p8,
                   "magnitude": np.sqrt((mu[:, :NEAR] ** 2).mean(-1)).mean(1), "logvar": lv[:, :NEAR].mean((1, 2))}
            for d in t["drops"]:
                j = int(round(d * RATE)) - 1 + k
                ok = (j >= 10) & (j < t["n"])
                for key, x in sig.items():
                    row = np.full(len(k), np.nan)
                    row[ok] = x[j[ok]]
                    cur[key].append(row)
        out[m] = {key: {"mean": np.nanmean(v, 0).tolist(), "sem": (np.nanstd(v, 0) / np.sqrt(np.sum(~np.isnan(v), 0))).tolist()}
                  for key, v in cur.items()}
    return out


# 4b. timing sharpness -----------------------------------------------------------

def timing(tracks, preds, W):
    """In the 8 s before each drop: how much of the predicted drop mass is in
    the right window? q = per-window drop probabilities normalised over the
    six windows; reports mean log q[true window] and the expected absolute
    timing error (s, window midpoints). `prior` = window lengths as q."""
    mid = np.array([(a + b) / 2 for a, b in WINDOWS])
    rows = []  # (track, step, true window, lead)
    for i, t in enumerate(tracks):
        now = (np.arange(t["n"]) + 1) / RATE
        for d in t["drops"]:
            for j in np.flatnonzero((now >= d - 8) & (now < d) & (np.arange(t["n"]) >= 10)):
                lead = d - now[j]
                rows.append((i, j, next(w for w, (a, b) in enumerate(WINDOWS) if a < lead <= b), lead))
    tix = np.array([r[0] for r in rows])
    onehot = np.zeros((len(tracks), len(rows)), np.float32)
    onehot[tix, np.arange(len(rows))] = 1
    true, lead = np.array([r[2] for r in rows]), np.array([r[3] for r in rows])

    def stats(q):
        ll = np.log(q[np.arange(len(rows)), true] + 1e-9)
        err = (q * np.abs(mid[None] - lead[:, None])).sum(1)
        return onehot @ ll, onehot @ err

    cnt = onehot.sum(1)
    out, boots = {"n_steps": len(rows)}, {}
    prior = np.array([b - a for a, b in WINDOWS], np.float64)
    allq = {"prior": [np.tile(prior / prior.sum(), (len(rows), 1))]}
    for m in preds:
        allq[m] = []
        for runs in preds[m]:
            p = np.array([sigmoid(runs[i][2][j]) for i, j, _, _ in rows], np.float64)
            allq[m].append(p / p.sum(1, keepdims=True))
    for m, qs in allq.items():
        ll, err = np.mean([stats(q) for q in qs], 0)
        b = np.stack([(W @ ll) / (W @ cnt), (W @ err) / (W @ cnt)], 1)
        boots[m] = b
        out[m] = {"loglik": summarise(ll.sum() / cnt.sum(), b[:, 0]), "abs_err_s": summarise(err.sum() / cnt.sum(), b[:, 1])}
    out["diff"] = {f"{a} - {b}": {"loglik": summarise(out[a]["loglik"]["value"] - out[b]["loglik"]["value"], boots[a][:, 0] - boots[b][:, 0]),
                                  "abs_err_s": summarise(out[a]["abs_err_s"]["value"] - out[b]["abs_err_s"]["value"], boots[a][:, 1] - boots[b][:, 1])}
                   for a, b in PAIRS if a in preds and b in preds}
    return out


# 5. repeated sections ---------------------------------------------------------

def repetition(tracks, preds, W, tail=2.0):
    """On repeat pairs (two similar 16 s spans with different continuations),
    using forecasts made in the last `tail` seconds of each span for the
    windows up to 8 s ahead."""
    rows = []  # (track, steps1, steps2)
    for i, t in enumerate(tracks):
        for a, b, span, _, _ in t["pairs"]:
            n = int(tail * RATE)
            s1 = int((a + span) * RATE) - n + np.arange(n) - 1
            s2 = int((b + span) * RATE) - n + np.arange(n) - 1
            if s2[-1] < t["n"] and t["valid"][s1, NEAR - 1].all() and t["valid"][s2, NEAR - 1].all():
                rows.append((i, s1, s2))
    out = {"pairs": len(rows), "tracks": len({r[0] for r in rows})}
    if not rows:
        return out
    tix = np.array([r[0] for r in rows])
    Wp = W[:, tix]  # [B, pairs]
    y1 = np.array([tracks[i]["y"][s1, :NEAR] for i, s1, _ in rows])
    y2 = np.array([tracks[i]["y"][s2, :NEAR] for i, _, s2 in rows])
    red = lambda x: x.reshape(len(rows), -1).sum(1)
    dy = y2 - y1
    out["target_rms_diff"] = float(np.sqrt((dy**2).mean()))
    boots = {}
    for m in preds:
        e1 = e2 = dd = dot = 0
        for runs in preds[m]:
            m1 = np.array([runs[i][0][s1, :NEAR].astype(np.float32) for i, s1, _ in rows])
            m2 = np.array([runs[i][0][s2, :NEAR].astype(np.float32) for i, _, s2 in rows])
            e1, e2 = e1 + red((y1 - m1) ** 2), e2 + red((y2 - m2) ** 2)
            dd, dot = dd + red((m2 - m1) ** 2), dot + red((m2 - m1) * dy)
        S = len(preds[m])
        e1, e2, dd, dot = e1 / S, e2 / S, dd / S, dot / S
        z1, z2, yy = red(y1**2), red(y2**2), red(dy**2)
        f = lambda w: np.stack([1 - (w @ e1) / (w @ z1), 1 - (w @ e2) / (w @ z2),
                                np.sqrt((w @ dd) / w.sum(-1) / y1[0].size), (w @ dot) / np.sqrt((w @ dd) * (w @ yy))], -1)
        pt, b = f(np.ones(len(rows))), f(Wp)
        boots[m] = b
        out[m] = {"r2_occ1": summarise(pt[0], b[:, 0]), "r2_occ2": summarise(pt[1], b[:, 1]),
                  "r2_occ2_minus_occ1": summarise(pt[1] - pt[0], b[:, 1] - b[:, 0]),
                  "forecast_rms_diff": summarise(pt[2], b[:, 2]), "cos_with_true_diff": summarise(pt[3], b[:, 3])}
    out["diff"] = {}
    for a, b in PAIRS:
        if a in preds and b in preds:
            g = lambda x, k: x[:, k]
            out["diff"][f"{a} - {b}"] = {
                "r2_gain": summarise(out[a]["r2_occ2_minus_occ1"]["value"] - out[b]["r2_occ2_minus_occ1"]["value"],
                                     (g(boots[a], 1) - g(boots[a], 0)) - (g(boots[b], 1) - g(boots[b], 0))),
                "forecast_rms_diff": summarise(out[a]["forecast_rms_diff"]["value"] - out[b]["forecast_rms_diff"]["value"],
                                               g(boots[a], 2) - g(boots[b], 2)),
                "cos_with_true_diff": summarise(out[a]["cos_with_true_diff"]["value"] - out[b]["cos_with_true_diff"]["value"],
                                                g(boots[a], 3) - g(boots[b], 3))}
    return out


def evaluate(tracks, preds, B=1000):
    W = weights(len(tracks), B)
    return {"n_tracks": len(tracks), "n_drops": int(sum(len(t["drops"]) for t in tracks)),
            "tracks_with_drops": int(sum(len(t["drops"]) > 0 for t in tracks)),
            "windows": WINDOWS, "r2": r2(tracks, preds, W), "drops": drops(tracks, preds, W[:300]),
            "conditional": conditional(tracks, preds, W), "aligned": aligned(tracks, preds),
            "timing": timing(tracks, preds, W),
            "repetition": repetition(tracks, preds, W)}


# figures ----------------------------------------------------------------------

COLORS = {"A-short": "#8a8a8a", "L-short": "#c2410c", "A-long": "#2a6fbb", "L-long": "#7b3fa0"}


def fig_scores(res, path):
    import matplotlib.pyplot as plt

    lab = [f"({a},{b}]" for a, b in WINDOWS]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    for j, m in enumerate(MODELS):
        if m not in res["r2"]:
            continue
        x = np.arange(6) + (j - 1.5) * 0.08
        for a, rows, key in ((ax[0], res["r2"][m]["r2"][:6], None), (ax[1], [d[m]["ap"] for d in res["drops"]], None),
                             (ax[2], [d[m]["auroc"] for d in res["drops"]], None)):
            v = np.array([r["value"] for r in rows])
            lo, hi = np.array([r["ci"] for r in rows]).T
            a.errorbar(x, v, yerr=[v - lo, hi - v], color=COLORS[m], marker="o", ms=4, lw=1.4, capsize=2, label=m)
    ax[1].plot(np.arange(6), [d["base_rate"] for d in res["drops"]], color="black", ls=":", lw=1, label="base rate")
    for a, title in zip(ax, ("R² of forecast change (vs predicting none)", "drop onset in window: average precision", "drop onset in window: AUROC")):
        a.set_xticks(np.arange(6), lab)
        a.set_xlabel("forecast window (s ahead)")
        a.set_title(title, loc="left", fontsize=10)
        a.grid(alpha=0.25)
    ax[0].axhline(0, color="black", lw=0.6)
    ax[0].legend(fontsize=8)
    ax[1].legend(fontsize=8)
    fig.suptitle(f"Test split: {res['n_tracks']} tracks, {res['n_drops']} drops; bars = 95 % bootstrap CI over tracks", fontsize=9)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_aligned(res, path):
    import matplotlib.pyplot as plt

    al = res["aligned"]
    t = np.array(al["t"])
    keys = [("p(4,8]", "P(drop in 4-8 s)", (-8, -4)), ("p(2,4]", "P(drop in 2-4 s)", (-4, -2)),
            ("magnitude", "predicted change, rms z (windows to 8 s)", None), ("logvar", "predicted log-variance (windows to 8 s)", None)]
    fig, ax = plt.subplots(4, 1, figsize=(10, 10), sharex=True, constrained_layout=True)
    for a, (k, title, span) in zip(ax, keys):
        for m in MODELS:
            if m not in al:
                continue
            mu, se = np.array(al[m][k]["mean"]), np.array(al[m][k]["sem"])
            a.plot(t, mu, color=COLORS[m], lw=1.5, label=m)
            a.fill_between(t, mu - se, mu + se, color=COLORS[m], alpha=0.18, lw=0)
        if span:
            a.axvspan(*span, color="#f5c518", alpha=0.2, lw=0)
        a.axvline(0, color="black", lw=1, ls="--")
        a.set_title(title + (" (yellow: when it should be high)" if span else ""), loc="left", fontsize=10)
        a.grid(alpha=0.25)
    ax[0].legend(fontsize=8, ncol=4, loc="upper left")
    ax[-1].set_xlabel("time relative to drop onset (s)")
    ax[-1].set_xticks(np.arange(-30, 11, 2))
    fig.suptitle(f"Drop-aligned model outputs, mean ± sem over {al['n_drops']} test drops (drops labelled non-causally)", fontsize=9)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def fig_track(t, runs, path, title=""):
    """One track: low band, build mask, drops, and P(drop within 8 s)."""
    import matplotlib.pyplot as plt

    x = (np.arange(t["n"]) + 1) / RATE
    fig, ax = plt.subplots(2, 1, figsize=(13, 4.5), sharex=True, constrained_layout=True)
    ax[0].plot(x, t["dz"][:, 0], color="#2a6fbb", lw=0.8, label="lowest mel band (z)")
    ax[0].plot(x, t["dz"][:, 5:8].mean(1), color="#c2410c", lw=0.8, label="upper bands (z)")
    ax[0].legend(fontsize=8, loc="lower right")
    for m in runs:
        ax[1].plot(x, p_within(runs[m][2]), color=COLORS[m], lw=1.1, label=m)
    ax[1].set_ylabel("P(drop within 8 s)")
    ax[1].legend(fontsize=8, ncol=4, loc="upper right")
    for a in ax:
        for d in t["drops"]:
            a.axvline(d, color="black", lw=1)
        for s, e in segments(t["build"]):
            a.axvspan((s + 1) / RATE, (e + 1) / RATE, color="#f5c518", alpha=0.3, lw=0)
        a.grid(alpha=0.25)
    ax[0].set_title(f"{title}  (black: drops; yellow: causal build detector firing)", loc="left", fontsize=9)
    ax[1].set_xlabel("time (s)")
    fig.savefig(path, dpi=90)
    plt.close(fig)
