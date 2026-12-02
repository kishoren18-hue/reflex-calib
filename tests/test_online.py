import numpy as np

from reflex_calib.data import MAG_COLS
from reflex_calib.features import build_features
from reflex_calib.online import SlipPredictor, StreamingFeatures, feature_names
from reflex_calib.synth import generate


def test_streaming_matches_batch():
    df = generate(n_trials_per_object=1, seed=3).reset_index(drop=True)
    F = build_features(df, window=10)
    assert list(F.columns) == feature_names()
    for _, g in list(df.groupby("trial", sort=False))[:3]:
        raw = g[MAG_COLS].to_numpy()
        s = StreamingFeatures(10)
        s.reset(np.median(raw[:10], axis=0))
        got = np.array([s.step(r) for r in raw])
        np.testing.assert_allclose(got, F.loc[g.index].to_numpy(), rtol=1e-6, atol=1e-6)


def test_predictor_roundtrip(tmp_path):
    df = generate(n_trials_per_object=3, seed=4).reset_index(drop=True)
    pred = SlipPredictor.train(df)
    path = tmp_path / "m.pkl"
    pred.save(path)
    pred2 = SlipPredictor.load(path)
    g = df[df["trial"] == df["trial"].iloc[0]]
    raw = g[MAG_COLS].to_numpy()
    s = pred2.stream()
    s.reset(np.median(raw[:10], axis=0))
    outs = [s.step(r) for r in raw]
    p_stream = np.array([o["p_slip"] for o in outs])
    p_batch = pred.predict_proba(build_features(g.reset_index(drop=True)))
    np.testing.assert_allclose(p_stream, p_batch, atol=1e-6)
    assert all(0 <= o["trust"] <= 1 for o in outs)
    assert 0 < pred.threshold < 1


def test_online_shift_matches_batch():
    import pytest
    from reflex_calib.shifts import OnlineShift, apply_shift

    df = generate(n_trials_per_object=1, seed=5).reset_index(drop=True)
    g = df[df["trial"] == df["trial"].iloc[0]].reset_index(drop=True)
    scale = g[MAG_COLS].to_numpy().std(0)
    for kind in ["none", "gain", "offset", "rotation", "drift"]:
        want = apply_shift(g, kind, 1.0, seed=2)[MAG_COLS].to_numpy()
        sh = OnlineShift(kind, 1.0, seed=2, scale=scale)
        got = np.array([sh(r, t) for r, t in zip(g[MAG_COLS].to_numpy(), g["t"])])
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-6, err_msg=kind)
    for kind in ["noise", "dead_mag", "wear"]:  # stochastic or state-based: check shape/behaviour
        sh = OnlineShift(kind, 1.0, seed=2, scale=scale)
        got = np.array([sh(r, t) for r, t in zip(g[MAG_COLS].to_numpy(), g["t"])])
        assert got.shape == (len(g), len(MAG_COLS)) and np.isfinite(got).all()
    with pytest.raises(ValueError):
        OnlineShift("melted")


def test_synth_helpers_reproduce_generate():
    from reflex_calib.synth import contact_response, geometry, render

    mix, base = geometry()
    assert mix.shape == (len(MAG_COLS), 3) and base.shape == (len(MAG_COLS),)
    skin = dict(gain=np.ones(len(MAG_COLS)), offset=np.zeros(len(MAG_COLS)), noise=0.0)
    z = render(contact_response(np.zeros((4, 3)), 1.0), mix, base, skin, np.random.default_rng(0))
    np.testing.assert_allclose(z, np.tile(base, (4, 1)))
