"""noise="ar1": the likelihood is exact, defaults do not move, and every method that uses the noise runs."""
import numpy as np
import pandas as pd
import pytest
from scipy.linalg import toeplitz
from scipy.stats import multivariate_t

import papilon as pp

MEDIA = ["search", "social"]


def _data(rho, n=120, seed=0):
    r, t = np.random.default_rng(seed), np.arange(n)
    e = r.normal(0, 25, n)
    for i in range(1, n):
        e[i] += rho * e[i - 1]
    x = {c: 50 * r.gamma(4, 1 / 4, n) for c in MEDIA}
    sales = 1000 + 60 * np.sin(2 * np.pi * t / 52.18) + sum(250 * v / (v + 50) for v in x.values()) + e
    return pd.DataFrame({"date": pd.date_range("2024-01-01", periods=n, freq="W-MON"), **x, "sales": sales})


@pytest.fixture(scope="module")
def fitted():
    return pp.MMM(_data(0.7), "sales", MEDIA, "date", noise="ar1", seed=3).fit()


@pytest.mark.parametrize("rho", [0.0, 0.6])
def test_likelihood_matches_the_multivariate_t(rho):
    m = pp.MMM(_data(0.7), "sales", MEDIA, "date", noise="ar1")
    m._set_rho(rho)
    n, z = len(m.y), m._init_point(m._fam)
    P, prior = m._unpack_batch(z[None], m._fam)
    mean = m._effects(P).sum(axis=2)[:, 0]
    X = m._base_x
    cov = toeplitz(rho ** np.arange(n)) / (1 - rho ** 2) + X @ np.diag(m._prior_sd ** 2) @ X.T
    want = multivariate_t(mean, m._b0 / m._a0 * cov, df=2 * m._a0).logpdf(m.y) + prior[0]
    assert m._log_post_batch(z[None], m._fam)[0] == pytest.approx(want, rel=1e-6)
    assert m._log_post(z, m._fam) == pytest.approx(want, rel=1e-6)


def test_learns_carryover_and_removes_it_from_the_residuals(fitted):
    assert 0.4 < fitted.noise_autocorrelation < 0.9
    assert abs(fitted.fit_metrics()["residual_autocorrelation"]) < 0.25
    plain = pp.MMM(_data(0.7), "sales", MEDIA, "date", seed=3).fit()
    assert plain.noise_autocorrelation == 0 and plain.fit_metrics()["residual_autocorrelation"] > 0.4
    with pytest.raises(ValueError, match="noise"):
        pp.MMM(_data(0.7), "sales", MEDIA, "date", noise="ar2")


def test_forecast_starts_from_the_last_residual_and_widens(fitted):
    p = fitted._predict(fitted.future_frame(30))
    sd = p["draws"].std(axis=1)
    assert sd[8:].mean() > 1.15 * sd[0]
    left = fitted.decompose()["residual"].iloc[-1]
    base = pp.MMM(fitted.data, "sales", MEDIA, "date", seed=3)
    base._draws = fitted._draws
    base._set_rho(fitted.noise_autocorrelation)
    base.y = base.y.copy()
    base.y[-1] += 100 / base.y_scale                     # a surprise in the last period lifts the first forecast
    moved = base._predict(fitted.future_frame(30))["mean"].mean(axis=1) - p["mean"].mean(axis=1)
    assert np.isfinite(left) and moved[0] > 20 and abs(moved[-1]) < 0.3 * moved[0]


def test_methods_and_saving(fitted, tmp_path):
    assert len(fitted.review()) and len(fitted.backtest(13)) == 13
    assert len(fitted.self_check(n_worlds=2)) == 4
    fitted.save(tmp_path / "m.papilon")
    again = pp.MMM.load(tmp_path / "m.papilon")
    assert again.noise_autocorrelation == pytest.approx(fitted.noise_autocorrelation)
    f = fitted.future_frame(4)
    pd.testing.assert_frame_equal(again.forecast(f), fitted.forecast(f))
    table = pp.MMM(_data(0.7), "sales", MEDIA, "date", noise="ar1", seed=3).compare_carryover({"geometric": [], "delayed": ["social"]})
    assert table.probability.sum() == pytest.approx(1)


def test_other_model_forms(fitted):
    df = fitted.data
    log = pp.MMM(df, "sales", MEDIA, "date", noise="ar1", link="log", seed=3).fit(n_starts=1)
    assert log.noise_autocorrelation > 0.3 and np.isfinite(log.forecast(log.future_frame(3))["predicted"]).all()
    parts = pd.DataFrame({"a": df.search * 0.4, "b": df.search * 0.6})
    assert np.isfinite(pp.split_channel(fitted, "search", parts)["roas_mean"]).all()
    steps = df.assign(visits=300 + 2 * df.social)
    funnel = pp.FunnelMMM(steps, "sales", MEDIA, "date", through={"visits": ["social"]}, model_kwargs={"noise": "ar1"}).fit(n_starts=1)
    assert funnel.outcome.noise_autocorrelation > 0.2
