"""Regional models whose regions share shocks (GeoMMM(shared_shocks=True))."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

import papilon as pp
from papilon.mmm.geo import _common_factor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from geo_shared import MEDIA, brand  # noqa: E402


def _model(df, **kw):
    return pp.GeoMMM(df, "sales", MEDIA, "date", "region", seed=1, shared_shocks=True, **kw)


@pytest.fixture(scope="module")
def fitted():
    df, truth = brand(5, 0.6, G=5, T=110)
    return _model(df).fit(n_starts=1), truth


def test_evidence_matches_a_direct_calculation():
    """With baselines and effects integrated out, sales are multivariate t."""
    G, T, K = 3, 40, len(MEDIA)
    m = _model(brand(3, 0.7, G=G, T=T)[0])
    P, _ = m._unpack_batch(m._init_point(m._fam)[None] + 0.1, m._fam)
    *_, got, F = m._joint_posterior(P, m._fam)
    p, s, width = m._p, m._s_hat, m._p + K
    Z, var, mean = np.zeros((G * T, G * width)), [], []
    for g in range(G):
        Z[g * T:(g + 1) * T, g * width:(g + 1) * width] = np.hstack([m._X[g], F[g][0]])
        mu = P["beta"][0] / s[g]
        var += [*m._sd_b2, *((P["tau"][0] * mu) ** 2 + 1e-10)]
        mean += [0.0] * p + list(mu)
    R = np.outer(m._load, m._load); np.fill_diagonal(R, 1.0)
    cov = np.kron(R, np.eye(T)) + Z @ np.diag(var) @ Z.T
    a0, b0 = m._j["a0"], m._j["b0"]
    direct = stats.multivariate_t(loc=Z @ np.array(mean), shape=cov * b0 / a0, df=2 * a0).logpdf((m._Yn / s[:, None]).ravel())
    assert got[0] == pytest.approx(direct - T * np.log(s).sum(), abs=1e-5)


def test_common_factor_recovers_loadings():
    load = np.array([0.9, 0.7, 0.5, 0.8, 0.3])
    R = np.outer(load, load); np.fill_diagonal(R, 1.0)
    assert np.allclose(_common_factor(R), load, atol=1e-3)
    assert np.allclose(_common_factor(np.eye(4)), 0.0, atol=1e-6)


def test_finds_the_shared_part_of_the_noise(fitted):
    assert 0.35 < fitted[0].shared_noise.mean() < 0.8
    assert pp.GeoMMM(brand(5, 0.6, G=3, T=60)[0], "sales", MEDIA, "date", "region").shared_noise is None


def test_forecast_of_the_total_is_wider_than_independent_regions_would_give(fitted):
    m = fitted[0]
    draws = m._predict(m.future_frame(6))["draws"]                     # (periods, draws, regions)
    assert draws.sum(axis=2).var(axis=1).mean() > 1.5 * draws.var(axis=1).sum(axis=1).mean()


def test_save_and_load(fitted, tmp_path):
    m = fitted[0]
    m.save(tmp_path / "m.papilon")
    back = pp.MMM.load(tmp_path / "m.papilon")
    assert np.allclose(back.shared_noise, m.shared_noise)
    future = m.future_frame(4)
    assert np.allclose(back.forecast(future)["p95"], m.forecast(future)["p95"])


def test_lift_test_moves_the_answer(fitted):
    plain = fitted[0]
    c, w = "social", plain.dates[60:66]
    row = {"channel": c, "start": w[0], "end": w[-1], "geos": ["R00", "R01"], "factor": 0}
    r0 = plain.get_roi().loc[c]
    lost = plain.contributions().query("region in ['R00', 'R01'] and date >= @w[0] and date <= @w[-1]")[c].sum()
    low = _model(plain.data, lift_tests=[{**row, "lift": -0.5 * lost, "se": 0.05 * lost}]).fit(n_starts=1).get_roi().loc[c]
    assert low.roas_mean < r0.roas_mean


@pytest.mark.slow
def test_ranges_hold_the_truth_when_regions_share_shocks():
    held = {False: [], True: []}
    for seed in range(200, 210):
        df, truth = brand(seed, 0.75)
        for shared in held:
            r = pp.GeoMMM(df, "sales", MEDIA, "date", "region", seed=1, shared_shocks=shared).fit().get_roi()
            held[shared] += [r.loc[c].roas_p05 <= truth[c] <= r.loc[c].roas_p95 for c in MEDIA]
    assert np.mean(held[True]) >= 0.8 > np.mean(held[False])
