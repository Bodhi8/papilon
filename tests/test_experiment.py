"""Geo experiment readout: recovers a known lift, holds zero on placebos, feeds MMM calibration."""
import numpy as np
import pandas as pd
import pytest

import papilon as pp
from papilon.experiment import counterfactual_total


def _panel(n_geos=30, n_days=150, lift=0.0, treated=6, seed=0):
    r = np.random.default_rng(seed)
    t = np.arange(n_days)
    size = np.exp(r.normal(6, 0.8, n_geos))
    load = r.normal(1, 0.4, n_geos)
    common = 0.1 * np.sin(2 * np.pi * t / 30) + 0.08 * np.sin(2 * np.pi * t / 7) + r.normal(0, 0.002, n_days).cumsum()
    y = size * np.exp(common[:, None] * load + r.normal(0, 0.03, (n_days, n_geos)))
    y[-28:, :treated] *= 1 + lift
    dates = pd.date_range("2026-01-01", periods=n_days)
    names = [f"g{i:02d}" for i in range(n_geos)]
    df = pd.DataFrame(y, index=dates, columns=names).stack().rename("sales").reset_index()
    df.columns = ["date", "region", "sales"]
    return df, names[:treated], dates[-28], dates[-1]


def test_recovers_known_lift():
    held, errs = [], []
    for seed in range(12):
        df, tr, s, e = _panel(lift=0.10, seed=seed)
        res = pp.GeoLiftTest(df, "sales", "date", "region", tr, s, e, placebos=30).fit().result
        held.append(res.lift_low < 10.0 < res.lift_high)
        errs.append(res.lift - 10.0)
        assert res.incremental > 0 and res.incremental_se > 0
    assert abs(np.mean(errs)) < 0.5 and np.sqrt(np.mean(np.square(errs))) < 1.0
    assert np.mean(held) >= 0.75


def test_null_test_range_holds_zero():
    df, tr, s, e = _panel(lift=0.0, seed=3)
    res = pp.GeoLiftTest(df, "sales", "date", "region", tr, s, e).fit().result
    assert res.lift_low < 0 < res.lift_high
    assert len(res.placebo_errors) == 50
    assert set(res.summary().columns) >= {"lift_pct", "lift_pct_low", "lift_pct_high", "incremental"}


def test_placebo_error_on_own_data():
    df, tr, s, e = _panel(seed=4)
    out = pp.GeoLiftTest(df, "sales", "date", "region", tr, s, e, placebos=20).placebo_error(n=40, seed=1)
    assert out["placebo_error"] < 5 and abs(out["bias"]) < 2
    assert 0.6 <= out["range_holds_zero"] <= 1.0


def test_large_penalty_matches_tbr():
    r = np.random.default_rng(1)
    pc = np.exp(r.normal(5, 0.5, 20)) * (1 + r.normal(0, 0.05, (80, 20)))
    pt = pc[:, :3] * 1.1
    qc = pc[-10:] * 1.02
    big = counterfactual_total(pt, pc, qc, penalty=1e12)
    xs = pc / pc.mean(0)
    xm, y = xs.mean(1), pt.sum(1)
    b = np.cov(xm, y, bias=True)[0, 1] / np.var(xm)
    tbr = ((qc / pc.mean(0)).mean(1) * b + (y.mean() - b * xm.mean())).sum()
    assert big == pytest.approx(tbr, rel=1e-6)


def test_lift_test_row_and_errors():
    df, tr, s, e = _panel(lift=0.05)
    res = pp.GeoLiftTest(df, "sales", "date", "region", tr, s, e).fit().result
    with pytest.warns(UserWarning, match="treated_share"):
        row = res.as_lift_test("paid_social", s, e, spend_change=-12000)
    assert row["spend_change"] == -12000 and row["lift"] == res.incremental and row["se"] == res.incremental_se
    with pytest.raises(ValueError):
        res.as_lift_test("paid_social", s, e)
    with pytest.raises(ValueError):
        pp.GeoLiftTest(df, "sales", "date", "region", ["nowhere"], s, e)
    with pytest.raises(ValueError):
        pp.GeoLiftTest(df, "sales", "date", "region", tr, "2026-01-05", "2026-03-01")


def test_model_choice_and_fixed_models():
    df, tr, s, e = _panel(lift=0.08, seed=2)
    auto = pp.GeoLiftTest(df, "sales", "date", "region", tr, s, e).fit().result
    assert auto.model in pp.experiment.MODELS
    assert set(auto.placebo_error_by_model) == set(pp.experiment.MODELS)
    assert auto.placebo_error_by_model[auto.model] == min(auto.placebo_error_by_model.values())
    for m in pp.experiment.MODELS:
        res = pp.GeoLiftTest(df, "sales", "date", "region", tr, s, e, model=m).fit().result
        assert res.model == m and abs(res.lift - 8.0) < 3.0
    with pytest.raises(ValueError):
        pp.GeoLiftTest(df, "sales", "date", "region", tr, s, e, model="magic")


def test_synthetic_control_weights_on_simplex():
    from papilon.experiment import _synthetic_control
    r = np.random.default_rng(0)
    pc = np.exp(r.normal(5, 0.5, 15)) * (1 + r.normal(0, 0.05, (60, 15)))
    pt = pc[:, :2] * 0.9
    _, w = _synthetic_control(pt, pc[:, 2:], pc[-5:, 2:])
    assert (w >= -1e-9).all() and w.sum() / pt.shape[1] == pytest.approx(1.0, abs=1e-3)
