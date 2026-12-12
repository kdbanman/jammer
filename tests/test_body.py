import numpy as np
import pytest
import torch

from jammer import bodydata as bd
from jammer.body import DT, FAST_LAG, KC_TAU, N_COORD, SLOW_EVERY, Body, BodyStream, rollout_stream

F, S = 12, 20


def make(use_slow=True, seed=0):
    torch.manual_seed(seed)
    body = Body(F, S, use_slow=use_slow)
    # default init is small; scale up so u and the stiffness targets move
    with torch.no_grad():
        for p in body.parameters():
            p.mul_(3.0)
    return body.eval()


def inputs(B=2, L=200, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, L, F, generator=g), torch.randn(B, L // SLOW_EVERY, S, generator=g)


def test_param_budget():
    assert sum(p.numel() for p in Body(14, 370).parameters()) < 300_000


def test_natural_frequencies_span():
    body = Body(F, S)
    k_lo, _ = body.stiffness_damping(torch.zeros(1, 2 * N_COORD))
    k_hi, _ = body.stiffness_damping(torch.ones(1, 2 * N_COORD))
    f_lo, f_hi = k_lo.sqrt() / (2 * np.pi), k_hi.sqrt() / (2 * np.pi)
    assert 0.45 < f_lo.min() < 0.6 and 3.5 < f_hi.max() < 4.2


def _simulate(body, u_fn, kc_fn, steps=3000, B=64):
    q, v = torch.zeros(B, N_COORD), torch.zeros(B, N_COORD)
    peak = 0.0
    for t in range(steps):
        q, v = body.physics(q, v, kc_fn(t, q, v), u_fn(t, q, v))
        peak = max(peak, q.abs().max().item())
    assert torch.isfinite(q).all()
    return peak


def test_stable_random_control():
    body = Body(F, S)
    g = torch.Generator().manual_seed(0)
    u = lambda t, q, v: torch.rand(q.shape, generator=g) * 2 - 1
    kc = lambda t, q, v: torch.rand(q.shape[0], 2 * N_COORD, generator=g)
    assert _simulate(body, u, kc) < 2.0


def test_stable_adversarial_control():
    """Bang-bang control pumping energy (u = sign(v)), at every corner of the
    stiffness/damping box, with resonant square waves, and with stiffness
    driven to pump parametrically through the controller's 1 s integrator."""
    body = Body(F, S)
    corners = [torch.tensor([s, z]).repeat_interleave(N_COORD)[None] for s in (0.0, 1.0) for z in (0.0, 1.0)]
    pump_u = lambda t, q, v: torch.where(v >= 0, 1.0, -1.0)
    peaks = [_simulate(body, pump_u, lambda t, q, v, c=c: c.expand(len(q), -1)) for c in corners]

    kc_state = {}

    def pump_kc(t, q, v):  # target: stiff while returning to centre, soft while leaving; least damping
        s = (q * v < 0).float()
        target = torch.cat([s, torch.zeros_like(s)], 1)
        kc = kc_state.get("kc", torch.full_like(target, 0.5))
        kc_state["kc"] = kc + (DT / KC_TAU) * (target - kc)  # the controller's 1 s integrator
        return kc_state["kc"]

    peaks.append(_simulate(body, pump_u, pump_kc))
    for hz in (0.5, 1.0, 2.0, 4.0, 12.5, 25.0):
        sq = lambda t, q, v, hz=hz: torch.full_like(q, 1.0 if int(2 * hz * t / 50) % 2 == 0 else -1.0)
        peaks.append(_simulate(body, sq, lambda t, q, v: corners[0].expand(len(q), -1)))
    assert max(peaks) < 6.0, peaks
    assert peaks[0] < 4.2  # softest, least damped corner: analytic estimate ~3.8


@pytest.mark.parametrize("use_slow", [True, False])
def test_unroll_bounded_for_any_weights(use_slow):
    body = make(use_slow, seed=3)
    with torch.no_grad():
        for p in body.parameters():
            p.mul_(20.0)  # saturate everything
        fast, slow = inputs(B=4, L=1000)
        out = body.unroll(5 * fast, 5 * slow)
    assert torch.isfinite(out["q"]).all() and out["q"].abs().max() < 6.0
    assert out["u"].abs().max() <= 1.0
    assert 0 <= out["stiff"].min() and out["stiff"].max() <= 1 and 0 <= out["damp"].min() and out["damp"].max() <= 1


@pytest.mark.parametrize("use_slow", [True, False])
def test_fast_lag_and_causality(use_slow):
    """Perturbing fast[T:] leaves q[< T + FAST_LAG] unchanged and changes
    q[T + FAST_LAG] (the lag is exactly 6 frames, not more)."""
    body = make(use_slow)
    fast, slow = inputs()
    T = 93
    fast2 = fast.clone()
    fast2[:, T:] += 1.0
    with torch.no_grad():
        a, b = body.unroll(fast, slow)["q"], body.unroll(fast2, slow)["q"]
    assert torch.equal(a[:, : T + FAST_LAG], b[:, : T + FAST_LAG])
    assert (a[:, T + FAST_LAG] != b[:, T + FAST_LAG]).any()


def test_slow_lag_and_causality():
    """slow[j] is first used at frame 10 (j + 1): one 5 Hz step late."""
    body = make(True)
    fast, slow = inputs()
    j = 7
    slow2 = slow.clone()
    slow2[:, j:] += 1.0
    with torch.no_grad():
        a, b = body.unroll(fast, slow), body.unroll(fast, slow2)
    first = SLOW_EVERY * (j + 1)
    for k in ("q", "stiff", "u"):
        assert torch.equal(a[k][:, :first], b[k][:, :first])
    assert (a["q"][:, first] != b["q"][:, first]).any()


def test_reactive_body_ignores_slow():
    body = make(False)
    fast, slow = inputs()
    with torch.no_grad():
        a, b, c = body.unroll(fast, slow)["q"], body.unroll(fast, slow + 5)["q"], body.unroll(fast, None)["q"]
    assert torch.equal(a, b) and torch.equal(a, c)


def test_stiffness_only_from_slow_pathway_and_rate_limited():
    body = make(True)
    fast, slow = inputs()
    with torch.no_grad():
        a, b = body.unroll(fast, slow), body.unroll(fast + torch.randn_like(fast), slow)
    assert torch.equal(a["stiff"], b["stiff"]) and torch.equal(a["damp"], b["damp"])
    assert not torch.equal(a["u"], b["u"])
    # 1 s leaky integrator: at most 2 % of the range per frame
    assert a["stiff"].diff(dim=1).abs().max() <= 0.02 + 1e-6


@pytest.mark.parametrize("use_slow", [True, False])
def test_streaming_equals_batched(use_slow):
    body = make(use_slow)
    fast, slow = inputs(B=3, L=237)  # length not a multiple of 10
    slow = torch.randn(3, 24, S)
    with torch.no_grad():
        out = body.unroll(fast, slow)
    for i in (0, 2):
        q, tension, effort = rollout_stream(body, fast[i], slow[i])
        assert q.shape == (237, N_COORD)
        np.testing.assert_allclose(q, out["q"][i].numpy(), atol=1e-5)
        np.testing.assert_allclose(tension, out["stiff"][i].mean(1).numpy(), atol=1e-5)
        np.testing.assert_allclose(effort, (out["u"][i] ** 2).mean(1).numpy(), atol=1e-5)
    assert np.abs(q).max() > 0.05  # the comparison is not between two flat lines


def test_stream_step_api():
    s = BodyStream(make(True))
    q, aux = s.step(np.zeros(F, np.float32))
    assert q.shape == (N_COORD,) and set(aux) == {"tension", "effort", "speed"}


# -- data ----------------------------------------------------------------------
def fake_raw(T=3007, seed=0, slow=False):
    r = np.random.default_rng(seed)
    t = dict(name=f"t{seed}", fast=r.normal(size=(T, F)).astype(np.float32) * 3 + 1, slow=None, labels={}, drops=[20.0])
    if slow:
        t["slow"] = r.normal(size=(T // 10, S)).astype(np.float32)
    return t


def test_prepare_shapes_and_stats():
    tracks, stats = bd.prepare([fake_raw(3007, 0), fake_raw(4100, 1)])
    t = tracks[0]
    assert t["fast"].shape == (3000, F) and t["slow"].shape == (300, 6 * F) and t["music"].shape == (600, bd.N_DESC)
    allfast = np.concatenate([x["fast"] for x in tracks])
    np.testing.assert_allclose(allfast.mean(0), 0, atol=1e-3)
    np.testing.assert_allclose(allfast.std(0), 1, atol=1e-3)
    # held-out tracks use the given statistics, not their own
    test, _ = bd.prepare([fake_raw(3000, 2)], stats)
    raw = fake_raw(3000, 2)["fast"]
    np.testing.assert_allclose(test[0]["fast"], (raw - stats["fast_mean"]) / stats["fast_std"], atol=1e-5)


def test_slow_standin_is_causal():
    x = np.random.default_rng(0).normal(size=(5000, F)).astype(np.float32)
    y = x.copy()
    j = 311
    y[10 * (j + 1) :] += 3.0  # change everything after the end of 5 Hz step j
    a, b = bd.slow_standin(x), bd.slow_standin(y)
    assert a.shape == (500, 6 * F)
    assert np.array_equal(a[: j + 1], b[: j + 1]) and not np.allclose(a[j + 1], b[j + 1])
    # 4 s mean at step j is the mean of the last 200 frames
    np.testing.assert_allclose(a[j, :F], x[10 * (j + 1) - 200 : 10 * (j + 1)].mean(0), atol=1e-5)


def test_target_views():
    tracks, _ = bd.prepare([fake_raw(6000, 0)])
    t, t0 = tracks[0], 1200
    now, nxt = bd.music_now(t, t0), bd.music_next(t, t0, delta=False)
    assert now.shape == (40, bd.N_DESC) and nxt.shape == (80, bd.N_DESC)
    np.testing.assert_allclose(now[0], t["fast"][t0 : t0 + 5, : bd.N_DESC].mean(0), atol=1e-6)
    np.testing.assert_allclose(nxt[0], t["fast"][t0 + 200 : t0 + 205, : bd.N_DESC].mean(0), atol=1e-6)
    np.testing.assert_allclose(nxt[-1], t["fast"][t0 + 595 : t0 + 600, : bd.N_DESC].mean(0), atol=1e-6)


def test_sample_batch():
    tracks, _ = bd.prepare([fake_raw(12000 + 500 * i, i) for i in range(4)])
    rng = np.random.default_rng(0)
    for _ in range(20):
        b = bd.sample_batch(tracks, 16, 200, rng, match_frac=0)
        assert b["fast"].shape == (16, 400, F) and b["slow"].shape == (16, 40, 6 * F)
        assert b["now"].shape == (16, 40, bd.N_DESC) and b["next"].shape == (16, 80, bd.N_DESC)
        tid, t0 = b["track"].numpy(), b["t0"].numpy()
        assert np.bincount(tid).max() == 8  # half from one track
        for i in set(tid):
            ts = np.sort(t0[tid == i])
            assert (np.diff(ts) >= bd.MIN_GAP).all()
            assert ts.min() >= bd.BURN_MAX and ts.max() + bd.OBS + bd.NEXT <= len(tracks[i]["fast"])
        assert (t0 % 10 == 0).all()
        # window alignment: fast ends at the end of the observed window
        i, s = tid[0], t0[0]
        assert np.array_equal(b["fast"][0].numpy(), tracks[i]["fast"][s - 200 : s + 200])
        assert np.array_equal(b["slow"][0].numpy(), tracks[i]["slow"][(s - 200) // 10 : (s + 200) // 10])


def test_sample_batch_shuffle_slow_and_short_tracks():
    tracks, _ = bd.prepare([fake_raw(12000, 0), fake_raw(12000, 1), fake_raw(800, 2)])  # last one too short
    rng = np.random.default_rng(0)
    a = bd.sample_batch(tracks, 8, 200, rng, shuffle_slow=True)
    assert a["slow"].shape == (8, 40, 6 * F) and 2 not in a["track"].tolist()
    i, s = a["track"][0].item(), a["t0"][0].item()
    assert not np.array_equal(a["slow"][0].numpy(), tracks[i]["slow"][(s - 200) // 10 : (s + 200) // 10])


def fake_export(root, names=("a", "b", "c"), T5=400):
    r = np.random.default_rng(0)
    (root / "tracks").mkdir()
    (root / "fast").mkdir()
    index = []
    for k, name in enumerate(names):
        f16 = lambda *shape: r.normal(size=shape).astype(np.float16)
        np.savez(
            root / "tracks" / f"{name}.npz",
            d=r.normal(size=(T5, 9)).astype(np.float32),
            long_mu=f16(T5, 6, 9), long_logvar=f16(T5, 6, 9), long_pdrop=r.uniform(0, 0.2, size=(T5, 6)).astype(np.float16),
            long_hidden=f16(T5, 256), short_mu=f16(T5, 6, 9), short_logvar=f16(T5, 6, 9),
            short_pdrop=r.uniform(size=(T5, 6)).astype(np.float16), label_drops=np.array([30.0, 50.0], np.float32),
        )
        np.save(root / "fast" / f"{name}.npy", f16(T5 * 10 + 3, 14))
        index.append(dict(name=name, split=["train", "train", "test"][k % 3], steps=T5, artist="x", title="y", licence="z", duration=T5 / 5))
    import json

    json.dump(dict(fast_columns=[], tracks=index), open(root / "index.json", "w"))


def test_export_loader_synthetic(tmp_path):
    fake_export(tmp_path)
    raw = bd.load_export_track(str(tmp_path / "tracks" / "a.npz"))
    assert raw["fast"].shape == (4000, 14) and raw["slow"].shape == (400, 370) and raw["fast"].dtype == np.float16
    assert raw["drops"] == [30.0, 50.0] and raw["fast_lags"] == [1] * 12 + [6, 6]
    assert bd.load_export_track(str(tmp_path / "tracks" / "a.npz"), "short")["slow"].shape == (400, 114)
    for variant, width in (("long", 370), ("short", 114), ("none", 1)):
        train, stats = bd.prepare(bd.load_export_corpus(str(tmp_path), variant, "train"))
        test, _ = bd.prepare(bd.load_export_corpus(str(tmp_path), variant, "test"), stats)
        assert len(train) == 2 and len(test) == 1 and train[0]["slow"].shape == (400, width)
        t = train[0]
        assert t["fast"].dtype == np.float16 and t["music"].shape == (800, 9)  # features stay raw float16
        if variant == "long":  # the cache holds the same rows as the single-track loader
            assert np.array_equal(np.asarray(t["slow"]), raw["slow"])
        f = bd.fast_of(t, 100, 300)
        assert f.dtype == np.float32 and f.shape == (200, 14)
        np.testing.assert_allclose(f, (np.asarray(raw["fast"][100:300], np.float32).clip(bd.EXPORT_FLOOR) - stats["fast_mean"]) / stats["fast_std"], atol=1e-5)
        b = bd.sample_batch(train, 4, 200, np.random.default_rng(0))
        body = Body(14, width, use_slow=variant != "none", fast_lags=t["fast_lags"])
        assert body.unroll(b["fast"], b["slow"])["q"].shape == (4, 400, N_COORD)
    named = bd.load_export_corpus(str(tmp_path), "long", names=["c"])
    assert [t["name"] for t in named] == ["c"]


def test_export_real_track_timing():
    """One real export track: 5 Hz row t describes the pooled fast frames
    [10 (t - 1), 10 t), i.e. only audio before t * 0.2 s -- one step earlier
    than the frame 10 (t + 1) at which the controller first uses slow[t]."""
    import os

    root = "data/export"
    if not os.path.isdir(os.path.join(root, "tracks")):
        pytest.skip("corpus export not present")
    name = bd.export_index(root)[0]["name"]
    path = os.path.join(root, "tracks", name + ".npz")
    raw = bd.load_export_track(path)
    d = np.load(path)
    T5 = len(raw["slow"])
    assert raw["fast"].shape == (10 * T5, 14) and raw["slow"].shape[1] == 370
    assert np.array_equal(raw["slow"][:, 108:114], d["long_pdrop"][:T5]) and np.array_equal(raw["slow"][:, 114:], d["long_hidden"][:T5])
    pooled = np.asarray(raw["fast"][:, :8], np.float32).reshape(T5, 10, 8).mean(1)
    np.testing.assert_allclose(d["d"][1:T5, :8], pooled[: T5 - 1], atol=0.02)
    tracks, _ = bd.prepare([raw])
    assert np.isfinite(bd.fast_of(tracks[0])).all() and np.isfinite(bd.slow_of(tracks[0])).all()


def test_per_column_lags():
    """Acoustic columns 1 frame late, LM columns 6: perturbing one column at
    frame T first moves q at T + its lag; streaming agrees with the batch."""
    lags = [1] * 10 + [6, 6]
    torch.manual_seed(0)
    body = Body(F, S, fast_lags=lags)
    with torch.no_grad():
        for p in body.parameters():
            p.mul_(3.0)
        fast, slow = inputs()
        base = body.unroll(fast, slow)["q"]
        for col, lag in ((0, 1), (11, 6)):
            f2 = fast.clone()
            f2[:, 93, col] += 1.0
            q = body.unroll(f2, slow)["q"]
            assert torch.equal(q[:, : 93 + lag], base[:, : 93 + lag]) and (q[:, 93 + lag] != base[:, 93 + lag]).any()
    q, _, _ = rollout_stream(body, fast[0], slow[0])
    np.testing.assert_allclose(q, base[0].numpy(), atol=1e-5)


def test_accent_corr_prefers_aligned_movement():
    from jammer.train_body import accent_corr

    onset = torch.zeros(2, 200)
    onset[:, 20::25] = 1.0
    def v(shift):
        x = torch.zeros(2, 200, N_COORD)
        x[:, :, 0] = torch.roll(onset, shift, 1) * 3
        return x
    aligned, late = accent_corr(v(0), onset), accent_corr(v(5), onset)
    assert aligned > 0.9 and late < 0.2
    x = v(0).requires_grad_()
    accent_corr(x, onset).backward()
    assert torch.isfinite(x.grad).all()


def test_forecast_tension(tmp_path):
    from jammer.eval_body import forecast_tension, tension_scaling

    fake_export(tmp_path)
    s = tension_scaling(str(tmp_path))
    assert 0 < s["lo"] < s["hi"] < 1
    x = forecast_tension(str(tmp_path), "a", 4000)
    assert x.shape == (4000,) and x.min() >= 0 and x.max() <= 1 and (x[:10] == 0).all()
    assert (x[10:20] == x[10]).all()  # row 0 held over frames 10..19


def test_e0_loader_and_end_to_end_step():
    import glob

    paths = sorted(glob.glob("data/signals/*.npz"))[:1]
    if not paths:
        pytest.skip("local E0 signals not present")
    from jammer.eval_body import retrieval
    from jammer.train_body import Heads, accent_corr, info_nce, reference_input

    tracks, _ = bd.prepare([bd.load_track(paths[0])])
    t = tracks[0]
    assert t["fast"].shape[1] == 12 and t["slow"].shape == (len(t["fast"]) // 10, 72) and np.isfinite(t["fast"]).all()
    b = bd.sample_batch(tracks, 8, 200, np.random.default_rng(0))
    body, heads = Body(12, 72), Heads()
    out = body.unroll(b["fast"], b["slow"])
    zn, zx = heads.observe(out["q"][:, 200:], 0.1)
    loss, _ = info_nce(zx, heads.enc_next(b["next"]), heads.scales()[1], bd.near_mask(b["track"], b["t0"]))
    (loss - accent_corr(out["v"][:, 200:], out["fast_in"][:, 200:, bd.FLUX_COL])).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in body.parameters())
    cfg = dict(noise=0.1, next_target="delta", reference=None)
    r = retrieval(body, heads, tracks, cfg, mode="burnin", hop_s=20.0)
    assert 0 <= r["same"]["next_top1"] <= 1 and r["n"] > 5
    assert r["matched"]["next_n_cand"] <= 17 and r["matched"]["next_n_cand"] <= r["same"]["next_n_cand"]
    assert r["all"]["next_n_cand"] == r["same"]["next_n_cand"]  # one track: the same candidates
    for kind, n_in in (("fast", 12), ("full", 84)):
        ref = Heads(n_in)
        x = reference_input(b, kind, [6] * 12)
        assert x.shape == (8, 100 if kind == "fast" else 200, n_in)
        assert ref.embed(x)[0].shape == (8, 64)
        assert retrieval(None, ref, tracks, {**cfg, "reference": kind}, hop_s=20.0)["n"] == r["n"]


def test_next_delta_target():
    tracks, _ = bd.prepare([fake_raw(6000, 0)])
    t, t0 = tracks[0], 1200
    raw, delta = bd.music_next(t, t0, delta=False), bd.music_next(t, t0)
    np.testing.assert_allclose(raw - delta, np.broadcast_to(bd.music_now(t, t0).mean(0), raw.shape), atol=1e-6)


def test_neighbour_table_and_matched_batches():
    # a track made of repeating 20 s sections, so present-matched windows exist
    r = np.random.default_rng(0)
    level = np.repeat(r.normal(size=(5, F)) * 3, 1000, axis=0)  # 5 sections of 20 s
    raw = dict(name="rep", fast=(np.tile(level, (4, 1)) + r.normal(size=(20000, F))).astype(np.float32), slow=None, labels={}, drops=[])
    tracks, _ = bd.prepare([raw, fake_raw(9000, 1)])
    t = tracks[0]
    G = bd.n_grid(t)
    assert t["summ"].shape == (G, 2 * bd.N_DESC) and t["nbr"].shape == (G, bd.NBR_K)
    # summary = mean / std of the now view, standardised
    g = 37
    now = bd.music_now(t, bd.grid_frame(g))
    _, stats = bd.prepare([raw, fake_raw(9000, 1)])
    np.testing.assert_allclose(t["summ"][g] * stats["summ_std"] + stats["summ_mean"], np.r_[now.mean(0), now.std(0)], atol=1e-4)
    gap = bd.MIN_GAP // bd.GRID
    for a in (5, 60, 150):
        nb = t["nbr"][a]
        nb = nb[nb >= 0]
        pts = np.sort(np.r_[a, nb])
        assert len(nb) >= 3 and (np.diff(pts) >= gap).all()
        # the nearest neighbour sits in the same section type as the anchor
        d_nb = np.linalg.norm(t["summ"][nb[0]] - t["summ"][a])
        assert d_nb <= np.median(np.linalg.norm(t["summ"] - t["summ"][a], axis=1))
    rng = np.random.default_rng(1)
    b = bd.sample_batch(tracks, 16, 200, rng, match_frac=0.5, match_group=4)
    assert b["fast"].shape[0] == 16
    tid, t0 = b["track"][:8].numpy(), b["t0"][:8].numpy()
    for grp in (slice(0, 4), slice(4, 8)):  # each group: >= 12 s apart within a track
        for i in set(tid[grp]):
            ts = np.sort(t0[grp][tid[grp] == i])
            assert (np.diff(ts) >= bd.MIN_GAP).all()
    m = bd.near_mask(b["track"], b["t0"])
    assert m.shape == (16, 16) and not m.diagonal().any() and torch.equal(m, m.T)


def test_observer_modes():
    from jammer.train_body import Heads

    torch.manual_seed(0)
    q = torch.randn(4, 200, N_COORD).cumsum(1) * 0.05
    pose = torch.randn(4, 1, N_COORD)
    for mode, blind in (("demean", True), ("velocity", True), ("raw", False)):
        h = Heads(observe=mode).eval()
        with torch.no_grad():
            a, b = h.observe(q, 0.0)[0], h.observe(q + pose, 0.0)[0]
        assert a.shape == (4, 64)
        assert torch.allclose(a, b, atol=1e-5) == blind  # blind to a static pose offset


def test_spectrum_bands():
    from jammer.eval_body import spectrum

    t = np.arange(50 * 100) / 50
    q = np.stack([np.sin(2 * np.pi * 0.5 * t), 2 * np.sin(2 * np.pi * 2 * t)], 1)
    share, wstd = spectrum(q)
    np.testing.assert_allclose(share, [0, 0.2, 0.8, 0], atol=1e-3)
    assert abs(wstd - (np.sqrt(0.5) + np.sqrt(2)) / 2) < 0.01


def test_level_is_causal_and_bounded():
    r = np.random.default_rng(0)
    x = r.normal(size=(6000, F)).astype(np.float32)
    x[3000:, 9:11] += 3.0  # gets loud half way
    y = x.copy()
    y[4000:] -= 5.0
    a, b = bd.causal_level(x), bd.causal_level(y)
    assert a.shape == (6000,) and np.abs(a).max() <= 2
    assert np.array_equal(a[:4000], b[:4000]) and not np.allclose(a[4000:], b[4000:])
    assert a[3100:3500].mean() > 1.0 and abs(a[2000:3000].mean()) < 0.5


def test_sync_metrics_recover_lag_and_beat():
    from jammer.eval_body import sync_metrics

    fps, T = 50, 50 * 120
    onset = np.zeros(T)
    onset[::25] = 1.0  # 120 bpm
    onset += 0.01 * np.random.default_rng(0).normal(size=T)
    speed = np.roll(onset, 10) + 0.2  # movement accents 0.2 s after the sound
    speed[50 * 60 :] *= 2  # twice as fast after a "drop" at 60 s
    q = np.zeros((T, N_COORD))
    q[:, 0] = np.cumsum(speed) / fps
    loud = np.r_[np.zeros(50 * 60), np.ones(50 * 60)]
    r = sync_metrics(q, onset, loud, [60.0], fps)
    assert abs(r["lag_s"] - 0.2) < 0.03 and r["xcorr_peak"] > 0.8
    assert abs(r["bpm"] - 120) < 3 and r["beat_share"] > 0.1  # a pulse train spreads over all harmonics
    assert abs(r["drop_energy_ratio"] - 4) < 0.5 and r["loud_corr"] > 0.9


@pytest.mark.parametrize("use_slow", [True, False])
def test_warmup_matches_plain_unroll_and_carries_no_gradient(use_slow):
    body = make(use_slow)
    fast, slow = inputs(B=2, L=300)
    with torch.no_grad():
        plain = body.unroll(fast, slow)
    fast.requires_grad_()
    out = body.unroll(fast, slow, warm=120)
    assert out["q"].shape[1] == 180 and out["fast_in"].shape[1] == 180
    np.testing.assert_allclose(out["q"].detach().numpy(), plain["q"][:, 120:].numpy(), atol=1e-6)
    out["q"].sum().backward()
    assert fast.grad[:, 120:].abs().sum() > 0 and fast.grad[:, :100].abs().sum() == 0
    # a sequence zero-padded at the front equals the unpadded one started from rest
    pad = 50
    fp = torch.cat([torch.zeros(1, pad, F), fast[:1].detach()], 1)
    sp = torch.cat([torch.zeros(1, pad // 10, S), slow[:1]], 1)
    with torch.no_grad():
        padded = body.unroll(fp, sp, warm=100, start=torch.tensor([pad]))
    np.testing.assert_allclose(padded["q"].numpy(), plain["q"][:1, 50:].numpy(), atol=1e-6)


def test_warm_batches_pad_before_track_start():
    tracks, _ = bd.prepare([fake_raw(9000, 0), fake_raw(9000, 1)])
    b = bd.sample_batch(tracks, 8, 200, np.random.default_rng(0), warm=3000)
    assert b["fast"].shape == (8, 3400, F) and b["slow"].shape == (8, 340, 6 * F) and b["level"].shape == (8, 400)
    for k in range(8):
        i, t0, s = b["track"][k].item(), b["t0"][k].item(), b["start"][k].item()
        assert s == max(3200 - t0, 0) and (b["fast"][k, :s] == 0).all()
        assert np.array_equal(b["fast"][k, s:].numpy(), tracks[i]["fast"][max(t0 - 3200, 0) : t0 + 200])
    assert (b["start"] > 0).any()


def test_train_resume_continues_step_optimiser_and_log(tmp_path, monkeypatch):
    """--resume picks up model, optimiser, step count and wall time from
    <name>_latest.pt and appends to the log."""
    import json
    import sys

    from jammer import train_body as tb

    root = tmp_path / "export"
    root.mkdir()
    fake_export(root, names=("a", "b", "c", "d"), T5=400)
    idx = json.load(open(root / "index.json"))
    for t, split in zip(idx["tracks"], ["train", "train", "val", "train"]):
        t["split"] = split
    json.dump(idx, open(root / "index.json", "w"))
    out = tmp_path / "out"
    base = ["train_body", "--name", "r", "--data", str(root), "--out", str(out), "--batch", "8", "--warm-max", "0",
            "--log-every", "1", "--eval-every", "1000", "--threads", "1"]
    monkeypatch.setattr(sys, "argv", base + ["--steps", "3"])
    tb.main()
    latest = out / "ckpt" / "r_latest.pt"
    a = torch.load(latest, weights_only=False)
    assert a["step"] == 3 and a["opt"] is not None
    monkeypatch.setattr(sys, "argv", base + ["--steps", "5", "--resume"])
    tb.main()
    b = torch.load(latest, weights_only=False)
    assert b["step"] == 5 and b["minutes"] >= a["minutes"]
    assert b["opt"]["state"][0]["step"] == 5  # Adam's own step count carried over
    assert [json.loads(l)["step"] for l in open(out / "r.jsonl")] == [1, 2, 3, 4, 5]
    body, heads, _ = tb.load_ckpt(str(out / "ckpt" / "r.pt"))  # evaluation still reads the checkpoint
    assert body is not None
