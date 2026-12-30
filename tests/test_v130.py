#   Copyright 2024 - 2026 Brian Curry / Vector1 Research
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
"""Features added after 1.2.0, checked against data with a known answer wherever one exists."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import papilon as pp
from papilon import planner as P
from papilon.mmm.transforms import geometric_adstock, hill

T = 156
DATES = pd.date_range("2023-01-02", periods=T, freq="W-MON")
WEEK = np.arange(T)


def curve(x, alpha, half):
    return hill(geometric_adstock(x / x.mean(), alpha), half)


def brand(seed, step=None, event=0.0):
    r = np.random.default_rng(seed)
    x = {c: 100 * r.gamma(3, 1, T) / 3 for c in ("tv", "search")}
    parts = {"tv": 260 * curve(x["tv"], 0.5, 1.0) * (np.where(WEEK >= 80, step, 1.0) if step else 1.0),
             "search": 180 * curve(x["search"], 0.2, 1.0)}
    y = 1000 + 40 * np.sin(2 * np.pi * WEEK / 52.18) + parts["tv"] + parts["search"] + r.normal(0, 15, T)
    y[[50, 102]] += event
    return (pd.DataFrame({"date": DATES, **x, "sales": y}), {c: parts[c].sum() / x[c].sum() for c in x})


def inside(roi, truth, slack=0.05):
    return all(roi.roas_p05[c] - slack <= v <= roi.roas_p95[c] + slack for c, v in truth.items())


@pytest.fixture(scope="module")
def stepped():
    df, truth = brand(1, step=0.5, event=300)
    m = pp.MMM(df, "sales", ["tv", "search"], "date", changepoints={"tv": [str(DATES[80].date())]},
               events={"sale": [str(DATES[50].date()), str(DATES[102].date())]}, seed=1).fit(n_starts=1)
    return df, truth, m


def test_changepoint_and_event_are_recovered(stepped):
    _, truth, m = stepped
    assert inside(m.get_roi(), truth)
    assert -0.65 < m.parameters().effect_change["tv"] < -0.3
    d = m.decompose()
    assert 250 < d.loc[50, "sale"] < 350 and d.loc[49, "sale"] == 0
    assert np.allclose(d[["baseline", "sale", "tv", "search"]].sum(axis=1), d.fitted)


@pytest.mark.parametrize("carry,sat", [("weibull_cdf", "tanh"), ("binomial", "log"), ("none", "root"), ("geometric", "none")])
def test_new_shapes_fit_save_and_plan(carry, sat, tmp_path):
    df, _ = brand(2)
    m = pp.MMM(df, "sales", ["tv", "search"], "date", carryover={"tv": carry}, saturation={"tv": sat, "search": sat}, seed=2,
               saturation_prior={"tv": (1.2, 0.3)}).fit(n_starts=1)
    assert m.gate_results[m.family.name()].passed
    m.save(tmp_path / "m.zip")
    q = pp.MMM.load(tmp_path / "m.zip")
    assert np.allclose(q.get_roi(), m.get_roi())
    f = m.future_frame(4)
    assert np.allclose(q.forecast(f).predicted, m.forecast(f).predicted)
    x = m.spend_raw.mean(axis=0) * 1.4
    idx = np.arange(40)
    comp = P._components(m, idx)
    want = m._curve(x / m.spend_scale).sum(axis=1)[idx] * m.y_scale
    assert np.allclose(P._steady_from(comp, x), want)
    if shutil.which("node"):
        engine = Path(P.__file__).parent / "planner_assets" / "engine.js"
        pay = {"media": m.media, "curves": {k: ([np.asarray(w).tolist() for w in v] if k in ("weights", "scales") else v if k == "saturation" else v.tolist())
                                           for k, v in comp.items()}}
        js = ("const fs=require('fs');const src=fs.readFileSync(process.argv[1],'utf8');const f=src.match(/function sat\\([\\s\\S]*?\\n  }/)[0];"
              "const sat=new Function(f+';return sat')();const c=JSON.parse(fs.readFileSync(0,'utf8')).curves;const x=" + json.dumps(x.tolist()) + ";"
              "console.log(JSON.stringify(c.half_sat.map((h,d)=>x.reduce((t,v,j)=>t+c.weights[j][d][0]*sat(c.saturation[j],v*c.scales[j][0],h[j],c.shape[d][j]),0))))")
        out = subprocess.run(["node", "-e", js, str(engine)], input=json.dumps(pay), capture_output=True, text=True, check=True)
        assert np.allclose(json.loads(out.stdout), want)


def test_log_link_recovers_and_refuses_the_planner(tmp_path):
    r = np.random.default_rng(3)
    x = {c: 100 * r.gamma(3, 1, T) / 3 for c in ("tv", "search")}
    e = {"tv": 0.3 * curve(x["tv"], 0.5, 1.0), "search": 0.2 * curve(x["search"], 0.2, 1.0)}
    y = 1000 * np.exp(0.1 * np.sin(2 * np.pi * WEEK / 52.18) + e["tv"] + e["search"] + r.normal(0, 0.015, T))
    m = pp.MMM(pd.DataFrame({"date": DATES, **x, "sales": y}), "sales", ["tv", "search"], "date", link="log", seed=3).fit(n_starts=1)
    assert inside(m.get_roi(), {c: np.sum(y * -np.expm1(-e[c])) / x[c].sum() for c in x})
    with pytest.raises(NotImplementedError):
        pp.scenario_planner(m, tmp_path / "p.html")


def test_planning_tools(stepped):
    _, _, m = stepped
    total = m.spend_raw.sum(axis=1).mean()
    g = m.optimize_budget(total, groups=[{"channels": ["tv"], "max": 0.8 * m.spend_raw[:, 0].mean()}])
    assert g.optimal_spend["tv"] <= 0.8 * m.spend_raw[:, 0].mean() * 1.001 and np.isclose(g.optimal_spend.sum(), total, rtol=1e-4)
    assert m.optimize_budget(total, objective="cvar").attrs["summary"]
    dear = m.optimize_budget(total, objective="mean", prices={"tv": 2.0})
    assert dear.optimal_spend["tv"] <= m.optimize_budget(total, objective="mean").optimal_spend["tv"] + 1e-6
    fl = m.compare_flighting("tv", 100)
    assert "contribution_mean" in fl and len(fl) >= 3
    assert m.optimize_to_target(target_marginal_roi=0.8) is not None


def test_portfolio_beats_the_current_split_and_keeps_the_budget():
    ms = {n: pp.MMM(brand(s)[0], "sales", ["tv", "search"], "date", seed=s).fit(n_starts=1) for n, s in (("a", 5), ("b", 6))}
    plan = pp.optimize_portfolio(ms, margins={"a": 1.0, "b": 0.2})
    s = plan.attrs["summary"]
    assert np.isclose(plan.optimal_spend.sum(), plan.current_spend.sum()) and s["expected_gain"] > 0
    moved = plan.groupby("model").change_in_spend.sum()
    assert moved["a"] > 0 > moved["b"]                                      # money follows margin
    assert (plan.optimal_spend / plan.current_spend).between(0.6999, 1.3001).all()
    with pytest.raises(ValueError):
        pp.optimize_portfolio(ms, bounds={("a", "tv"): (0, 1), ("a", "search"): (0, 1), ("b", "tv"): (0, 1), ("b", "search"): (0, 1)})


def test_checks_run_and_flag(stepped):
    df, _, m = stepped
    r = m.review()
    assert set(r.status) <= {"pass", "look", "fix"} and r.status["sampling"] == "pass"
    cv = m.cross_validate(2, 8)
    assert len(cv) == 2 and (cv.mape < 0.05).all()
    assert m.fit_metrics() is not None and len(m.prior_posterior()) == 2 and len(m.prior_sensitivity()) >= 2
    bad = df.assign(copy=df.tv * 1.01 + np.random.default_rng(0).normal(0, 1, T)).drop(index=[30])
    c = pp.check_data(bad, "sales", ["tv", "copy", "search"], "date")
    fix = c[c.status == "fix"]
    assert "missing periods" in set(fix.check) and {"tv", "copy"} <= set(fix.column) and "search" not in set(fix.column)


# ------------------------------------------------------------------ regions
def regions(seed, n_geos=6):
    r = np.random.default_rng(seed)
    media, alpha, half, mu = ["search", "social", "video"], [0.2, 0.45, 0.6], [0.9, 1.1, 1.3], [0.12, 0.18, 0.25]
    rows, num, den, lift = [], np.zeros(3), np.zeros(3), 0.0
    for g in range(n_geos):
        size = r.uniform(0.5, 3)
        base = 600 * size * (1 + 0.1 * np.sin(2 * np.pi * WEEK / 52.18))
        email = r.poisson(5, T).astype(float)
        y = base + 0.1 * base.mean() * curve(email, 0.3, 1.0)
        row = {"date": DATES, "region": f"r{g}", "email": email}
        for j, c in enumerate(media):
            x, b = size * 40 * r.gamma(4, 1, T) / 4, mu[j] * np.exp(r.normal(0, 0.25))
            f = lambda v, x=x, b=b, j=j: b * hill(geometric_adstock(v / x.mean(), alpha[j]), half[j]) * base.mean()
            y = y + f(x); row[c] = x; num[j] += f(x).sum(); den[j] += x.sum()
            if c == "video" and g < 2:
                dark = x.copy(); dark[60:66] = 0
                lift += (f(dark) - f(x))[60:73].sum()
        rows.append(pd.DataFrame({**row, "sales": y + r.normal(0, 0.03 * base.mean(), T)}))
    return pd.concat(rows, ignore_index=True), dict(zip(media, num / den)), lift


def test_regional_model_uses_tests_forecasts_and_plans(tmp_path):
    df, truth, lift = regions(0)
    kw = dict(target="sales", media=list(truth), date_col="date", geo_col="region", organic=["email"], seed=0)
    test = {"channel": "video", "start": DATES[60], "end": DATES[65], "geos": ["r0", "r1"], "factor": 0, "lift": lift, "se": abs(lift) * 0.05}
    plain = pp.GeoMMM(df, **kw).fit(n_starts=1)
    m = pp.GeoMMM(df, **kw, lift_tests=[test]).fit(n_starts=1)
    width = lambda q: q.get_roi().roas_p95["video"] - q.get_roi().roas_p05["video"]
    assert inside(plain.get_roi(), truth) and inside(m.get_roi(), truth) and width(m) < width(plain)
    d = m.decompose()
    assert len(d) == T and np.allclose(d[["baseline", *m.channels]].sum(axis=1), d.fitted) and d.residual.abs().mean() < 0.02 * d.actual.mean()
    s = m.backtest(10).attrs["summary"]
    assert s["mape"] < 0.03 and s["coverage_90"] >= 0.7 and len(s["mape_by_region"]) == 6
    f = m.future_frame(5, spend={"video": 300})
    assert np.isclose(f.groupby("date").video.sum().iloc[0], 300)
    assert np.isclose(m.forecast(f, by_geo=True).predicted.sum(), m.forecast(f).predicted.sum())
    total = m.spend_raw.sum(axis=1).mean()
    o = m.optimize_regions(total)
    assert np.isclose(o.optimal_spend.sum(), total) and o.attrs["summary"]["expected_lift"] > 0
    assert m.self_check(2, n_starts=1).attrs["summary"] and len(m.review()) > 4
    m.save(tmp_path / "g.zip")
    q = pp.GeoMMM.load(tmp_path / "g.zip")
    assert np.allclose(q.get_roi(), m.get_roi()) and np.allclose(q.forecast(f).predicted, m.forecast(f).predicted)
    with pytest.raises(ValueError):
        pp.GeoMMM(df, **kw, lift_tests=[{**test, "geos": ["nowhere"]}])


def test_reach_frequency_forecast_keeps_the_fitted_units():
    r = np.random.default_rng(4)
    reach, freq = r.uniform(5, 30, T), r.uniform(1, 8, T)
    inp = reach * freq ** 2 / (freq ** 2 + 9)
    y = 1000 + 300 * curve(inp, 0.4, 1.0) + r.normal(0, 10, T)
    df = pd.DataFrame({"date": DATES, "ctv": reach * freq, "reach": reach, "freq": freq, "sales": y})
    m = pp.MMM(df, "sales", ["ctv"], "date", reach_frequency={"ctv": ("reach", "freq")}, seed=4).fit(n_starts=1)
    f = m.future_frame(12)
    f["reach"] *= 5                                                        # new units must not rescale the history
    src = m._sources(pd.concat([df, f], ignore_index=True)[["ctv", "reach", "freq"]])
    assert np.allclose(m._effects(m._draws, src=src)[:T], m._effects(m._draws))


# ----------------------------------------------------- funnel, campaigns, tests
def test_funnel_adds_the_indirect_path():
    r = np.random.default_rng(0)
    tv, search = (100 * r.gamma(3, 1, T) / 3 for _ in range(2))
    step = 500 + 300 * curve(tv, 0.6, 1.0) + r.normal(0, 20, T)
    direct = 60 * curve(tv, 0.6, 1.0)
    y = 1000 + direct + 150 * curve(search, 0.2, 1.0) + 0.6 * step + r.normal(0, 15, T)
    f = pp.FunnelMMM(pd.DataFrame({"date": DATES, "tv": tv, "search": search, "visits": step, "sales": y}), "sales",
                     ["tv", "search"], "date", through={"visits": ["tv"]}).fit(n_starts=1)
    roi, true = f.get_roi(), (direct + 180 * curve(tv, 0.6, 1.0)).sum() / tv.sum()
    assert roi.total_p05["tv"] <= true <= roi.total_p95["tv"] and roi.indirect_share["tv"] > 0.5 and roi.indirect_roas["search"] == 0
    assert 0.45 < f.step_values().outcome_per_unit["visits"] < 0.75
    with pytest.raises(ValueError):
        pp.FunnelMMM(pd.DataFrame(), "sales", ["tv"], "date", through={"visits": ["radio"]})


def test_split_channel_ranks_campaigns_and_adds_up():
    r = np.random.default_rng(7)
    x = 100 * r.gamma(3, 1, T) / 3
    share = r.dirichlet([2, 2, 2], T)
    part = 400 * curve(x, 0.2, 1.0)[:, None] * share * np.array([0.5, 1.0, 1.5])
    df = pd.DataFrame({"date": DATES, "search": x, "sales": 1000 + part.sum(axis=1) + r.normal(0, 10, T)})
    m = pp.MMM(df, "sales", ["search"], "date", seed=7).fit(n_starts=1)
    s = pp.split_channel(m, "search", pd.DataFrame(x[:, None] * share, columns=list("abc")))
    assert s.roas_mean["a"] < s.roas_mean["b"] < s.roas_mean["c"] and (s.learned > 0.2).all()
    assert np.isclose((s.roas_mean * s.spend).sum() / s.spend.sum(), m.get_roi().roas_mean["search"], rtol=0.05)
    with pytest.raises(ValueError):
        pp.split_channel(m, "search", pd.DataFrame({"a": x / 2}))


def test_design_geo_test_finds_a_quiet_group():
    r = np.random.default_rng(1)
    wide = {f"g{i}": r.uniform(1, 6) * (100 + 8 * np.sin(2 * np.pi * WEEK / 52) + r.normal(0, 3, T)) for i in range(20)}
    df = pd.DataFrame(wide, index=DATES).rename_axis("date").reset_index().melt("date", var_name="region", value_name="sales")
    d = pp.design_geo_test(df, "sales", "date", "region", 6, shares=(0.2, 0.4), never_treat=["g0"], tries=10)
    assert len(d) == 2 and (d.detectable_lift_pct > d.error_pct).all() and (d.actual_share - d.share).abs().max() < 0.15
    assert all("g0" not in g for g in d.regions) and all("g0" in c for c in d.attrs["groups"].values())


def test_holidays():
    h = pp.holidays("2025-01-01", "2026-12-31", names=["black_friday", "easter", "memorial_day"])
    assert h["black_friday"]["dates"] == ["2025-11-28", "2026-11-27"]
    assert h["easter"]["dates"] == ["2025-04-20", "2026-04-05"] and h["memorial_day"]["dates"] == ["2025-05-26", "2026-05-25"]
    with pytest.raises(ValueError):
        pp.holidays("2025-01-01", "2025-12-31", names=["no_such_day"])


# ------------------------------------------------- customers, choices, products
def test_rfm_summary_counts_repeat_days():
    o = pd.DataFrame({"c": [1, 1, 1, 2, 3, 3], "v": [5, 10, 20, 7, 1, 2],
                      "d": ["2026-01-01", "2026-01-08", "2026-01-22", "2026-01-10", "2026-01-05", "2026-01-05"]})
    f = pp.rfm_summary(o, "c", "d", "v", end="2026-01-29")
    assert f.frequency.tolist() == [2, 0, 0] and f.recency[1] == 3 and f["T"][1] == 4 and f.value[1] == 15


@pytest.mark.parametrize("model,truth", [(pp.BGNBD, (0.8, 6.0, 0.8, 2.5)), (pp.ParetoNBD, (0.8, 6.0, 0.7, 10.0))])
def test_buying_models_recover_and_forecast(model, truth):
    r, n, ahead = np.random.default_rng(1), 4000, 26
    rate, age = r.gamma(truth[0], 1 / truth[1], n), r.uniform(30, 80, n)
    leave = r.beta(truth[2], truth[3], n) if model is pp.BGNBD else r.exponential(1 / r.gamma(truth[2], 1 / truth[3], n))
    rows = []
    for i in range(n):
        t = x = last = later = 0
        while True:
            t += r.exponential(1 / rate[i])
            if t > age[i] + ahead or (model is pp.ParetoNBD and t > leave[i]):
                break
            if t <= age[i]:
                x, last = x + 1, t
            else:
                later += 1
            if model is pp.BGNBD and r.random() < leave[i]:
                break
        rows.append((x, last, age[i], later))
    d = pd.DataFrame(rows, columns=["frequency", "recency", "T", "later"])
    m = model().fit(d)
    s = m.summary()
    assert np.allclose(s.estimate[:2], truth[:2], rtol=0.2)
    assert m.total_purchases(d, ahead, n=20)["mean"] == pytest.approx(d.later.sum(), rel=0.1)
    p = m.probability_alive(d)
    assert np.all((p >= 0) & (p <= 1)) and np.corrcoef(m.expected_purchases(d, ahead), d.later)[0, 1] > 0.6
    v = pp.customer_lifetime_value(m, d.assign(value=10.0), 26, margin=0.5)
    assert np.allclose(v.lifetime_value, v.expected_purchases * 5, rtol=1e-6)


def test_gamma_gamma_recovers_average_spend():
    r, n = np.random.default_rng(2), 4000
    x, nu = r.integers(1, 12, n), r.gamma(4, 1 / 30, n)
    d = pd.DataFrame({"frequency": x, "value": r.gamma(6 * x, 1 / nu) / x})
    g = pp.GammaGamma().fit(d)
    assert g.expected_value(d).mean() == pytest.approx((6 / nu).mean(), rel=0.03)
    assert np.mean((g.expected_value(d) - 6 / nu) ** 2) < np.mean((d.value - 6 / nu) ** 2)      # beats the raw average


def test_subscription_model_matches_the_published_example():
    m = pp.ShiftedBetaGeometric().fit([1000, 869, 743, 653, 593, 551, 517, 491])      # Fader and Hardie (2007): 0.668, 3.806
    assert m.params["alpha"] == pytest.approx(0.668, rel=0.02) and m.params["beta"] == pytest.approx(3.806, rel=0.02)
    assert m.survival(12).active.iloc[-1] == pytest.approx(0.38, abs=0.01)
    assert m.lifetime_value(100, 0.1, renewals=2) > m.lifetime_value(100, 0.1)         # survivors are the loyal ones


def choices(kind, n=2000, seed=0):
    r, J = np.random.default_rng(seed), 4
    price, shown, who = r.uniform(1, 5, (n, J)), r.integers(0, 2, (n, J)), np.repeat(np.arange(n // 5), 5)
    b = -0.9 + (0.6 * r.normal(size=n // 5)[who] if kind == "mixed" else np.zeros(n))
    V = np.array([0, 0.5, -0.3, 0.8]) + b[:, None] * price + 0.7 * shown
    if kind == "nested":
        P_, top = np.zeros((n, J)), []
        for nest in ([0, 1], [2, 3]):
            e = np.exp(V[:, nest] / 0.4)
            P_[:, nest] = e / e.sum(axis=1, keepdims=True); top.append(0.4 * np.log(e.sum(axis=1)))
        q = np.exp(np.array(top).T); q /= q.sum(axis=1, keepdims=True)
        P_ *= q[:, [0, 0, 1, 1]]
    else:
        P_ = np.exp(V); P_ /= P_.sum(axis=1, keepdims=True)
    y = (P_.cumsum(axis=1) < r.random((n, 1))).sum(axis=1).clip(max=J - 1)
    return pd.DataFrame({"visit": np.repeat(np.arange(n), J), "item": list("abcd") * n, "price": price.ravel(), "shown": shown.ravel(),
                         "who": np.repeat(who, J), "bought": (np.arange(J) == y[:, None]).astype(int).ravel()})


@pytest.mark.parametrize("kind,kw", [("plain", {}), ("nested", {"nests": {"x": ["a", "b"], "y": ["c", "d"]}}),
                                     ("mixed", {"random": ["price"], "person_col": "who", "simulations": 128})])
def test_choice_models_recover(kind, kw):
    m = pp.ChoiceModel(choices(kind), "visit", "item", "bought", ["price", "shown"], **kw).fit()
    s = m.summary().estimate
    assert s["price"] == pytest.approx(-0.9, abs=0.15) and s["shown"] == pytest.approx(0.7, abs=0.2)
    if kind == "nested":
        assert s["x (closeness)"] == pytest.approx(0.6, abs=0.15)
    if kind == "mixed":
        assert s["price (spread)"] == pytest.approx(0.6, abs=0.2)
    e = m.elasticities("price")
    assert (np.diag(e) < 0).all() and (e.to_numpy()[~np.eye(4, dtype=bool)] > 0).all()
    assert np.isclose(m.shares(n=20).share.sum(), 1)


def test_maxdiff_recovers_shares():
    r, u, rows = np.random.default_rng(3), np.array([0, 0.5, 1, 1.5, -1, -0.5]), []
    for t in range(1500):
        it = r.choice(6, 4, replace=False)
        b = it[np.argmax(u[it] + r.gumbel(size=4))]
        rest = it[it != b]
        w = rest[np.argmax(-u[rest] + r.gumbel(size=3))]
        rows += [(t, "abcdef"[i], int(i == b), int(i == w)) for i in it]
    s = pp.maxdiff_scores(pd.DataFrame(rows, columns=["t", "item", "best", "worst"]), "t", "item", "best", "worst")
    assert np.allclose(s.share.reindex(list("abcdef")), np.exp(u) / np.exp(u).sum(), atol=0.04)


def test_bass_recovers_and_forecasts():
    F = lambda t, p=0.015, q=0.4: (1 - np.exp(-(p + q) * t)) / (1 + q / p * np.exp(-(p + q) * t))
    t, r = np.arange(1, 21), np.random.default_rng(5)
    y = np.maximum(np.sqrt(1e5 * (F(t) - F(t - 1))) + r.normal(0, 3, 20), 0) ** 2
    s = pp.BassDiffusion().fit(y).summary()
    assert s.estimate["market"] == pytest.approx(1e5, rel=0.06) and s.estimate["q"] == pytest.approx(0.4, rel=0.1)
    f = pp.BassDiffusion().fit(y[:10]).forecast(5)
    assert ((f.p05 <= y[10:15]) & (y[10:15] <= f.p95)).mean() >= 0.6


def test_compare_carryover_keeps_changepoints(stepped):
    df, truth, one = stepped
    m = pp.MMM(df, "sales", ["tv", "search"], "date", changepoints={"tv": [str(DATES[80].date())]},
               events={"sale": [str(DATES[50].date()), str(DATES[102].date())]}, seed=1)
    m.compare_carryover({"plain": [], "tv_delayed": ["tv"]}, n_starts=1)
    assert m.family.cps == one.family.cps
    assert -0.65 < m.parameters().effect_change["tv"] < -0.3
    assert inside(m.get_roi(), truth)


def test_compare_carryover_keeps_the_carryover_of_other_channels(monkeypatch):
    df, _ = brand(2)
    for kind in ("weibull", "weibull_cdf", "binomial", "none"):
        m = pp.MMM(df, "sales", ["tv", "search"], "date", carryover={"tv": "delayed", "search": kind})
        seen = {}
        monkeypatch.setattr(m, "compare_models", lambda specs, *a: seen.update(specs))
        m.compare_carryover({"plain": [], "tv_delayed": ["tv"], "search_delayed": ["search"]})
        assert seen["plain"]["carryover"] == {"tv": "geometric", "search": kind}
        assert seen["tv_delayed"]["carryover"] == {"tv": "delayed", "search": kind}
        assert seen["search_delayed"]["carryover"] == {"tv": "geometric", "search": "delayed"}
