"""A test run in some regions, entered in a national model: the row says what the regions ran, and the
model lands nearer the known return than it does with the regional stop entered as a small national cut.

``python -m tests.test_regional_lift_test 100`` prints the 100-brand table quoted in docs/geo-experiments.md
(900 model fits, about half an hour on two cores).
"""
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
import pytest

import papilon as pp
from papilon.loop import Loop
from papilon.mmm.transforms import geometric_adstock, hill

MEDIA, WEEKS, TEST, COOL = ["search", "social", "video"], 116, 6, 4
T0 = WEEKS - TEST - COOL
DATES = pd.date_range("2024-10-07", periods=WEEKS, freq="W-MON")
WINDOW = ("social", DATES[T0], DATES[T0 + TEST - 1])


def _brand(seed, multiple=1.0):
    """One brand in 30 regions ($ thousands). In 6 of them social runs at ``multiple`` times plan for six weeks.

    Search and social budgets follow demand the model never sees. From "Geo Holdout Test or Spend Increase?",
    https://papilon-mmm.com/articles/geo-holdout-test-or-spend-increase/
    """
    r, t = np.random.default_rng(seed), np.arange(WEEKS)
    demand = np.zeros(WEEKS)
    for i in range(1, WEEKS):
        demand[i] = 0.8 * demand[i - 1] + r.normal(0, 0.02)
    size = r.lognormal(0, 0.5, 30)
    size /= size.sum()
    treated = r.choice(30, 6, replace=False)
    base = 1000 * (1 + 0.08 * np.sin(2 * np.pi * t / 52.18) + demand)
    level = {"search": 40, "social": 60, "video": 50}
    plan = {c: level[c] * r.gamma(6, 1 / 6, WEEKS) * np.exp(3 * demand * (c != "video")) for c in MEDIA}
    true = {c: {"half": level[c] * np.exp(r.uniform(*np.log([0.4, 2.5]))), "roas": r.uniform(0.8, 3),
                "alpha": r.uniform(0.2, 0.6)} for c in MEDIA}
    rows, change, mix = [], 0.0, 0.0
    for g in range(30):
        spend = {c: plan[c] * r.lognormal(0, 0.1, WEEKS) for c in MEDIA}
        actual = dict(spend)
        if g in treated:
            actual["social"] = spend["social"].copy()
            actual["social"][T0:T0 + TEST] *= multiple
            change += size[g] * (actual["social"] - spend["social"]).sum()
        sales = base * (1 + r.normal(0, 0.05, WEEKS))
        for c in MEDIA:
            p = true[c]
            curve = lambda x: hill(geometric_adstock(x, p["alpha"], 8), p["half"])  # noqa: B023, E731
            beta = p["roas"] * plan[c].sum() / curve(plan[c]).sum()
            local = r.lognormal(0, 0.15)
            mix += size[g] * local * (c == "social")
            sales = sales + beta * local * curve(actual[c])
        rows.append(pd.DataFrame({"date": DATES, "region": f"r{g:02d}", "sales": size[g] * sales,
                                  **{c: size[g] * actual[c] for c in MEDIA}}))
    return pd.concat(rows, ignore_index=True), [f"r{g:02d}" for g in treated], change, mix * true["social"]["roas"]


def _readout(seed, multiple=0.0):
    df, treated, change, roas = _brand(seed, multiple)
    res = pp.GeoLiftTest(df, "sales", "date", "region", treated, DATES[T0], DATES[-1]).fit().result
    before = df[df.date < DATES[T0]].groupby("region")["social"].sum()
    return df, treated, change, roas, res, before


def _total(df):
    return df.groupby("date", as_index=False)[["sales"] + MEDIA].sum()


def _roas(data, row):
    model = pp.MMM(data, "sales", MEDIA, "date", lift_tests=[{**row, "readout": COOL}], seed=1).fit()
    return model.get_roi().loc["social", "roas_mean"]


def test_row_is_scaled_and_keeps_the_factor_the_regions_ran():
    _, _, change, _, res, _ = _readout(0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        row = res.as_lift_test(*WINDOW, factor=0, treated_share=0.2)
        geo = res.as_lift_test(*WINDOW, spend_change=change, geos=["r01", "r02"])
    assert row["lift"] == pytest.approx(5 * res.incremental) and row["se"] == pytest.approx(5 * res.incremental_se)
    other = res.as_lift_test(*WINDOW, factor=0, treated_share=1.3, data_has_test=False)
    assert row["factor"] == 0 and row["share_changed"] == 0.2 and "spend_change" not in row
    assert other["lift"] == pytest.approx(res.incremental / 1.3) and "share_changed" not in other
    assert geo["lift"] == res.incremental and geo["se"] == res.incremental_se and geo["spend_change"] == change


@pytest.mark.parametrize("multiple", [0.0, 2.0])
def test_share_changed_measures_from_usual_spend(multiple):
    """The national row predicts the same lift as the test entered on data where it never ran."""
    national, clean = _total(_brand(0)[0]), _total(_brand(0)[0])
    weeks = national.date.between(DATES[T0], DATES[T0 + TEST - 1])
    national.loc[weeks, "social"] *= 1 - 0.2 + 0.2 * multiple          # a fifth of spend ran at `multiple`
    row = {"channel": "social", "start": WINDOW[1], "end": WINDOW[2], "lift": -500, "se": 50, "factor": multiple}
    seen = pp.MMM(national, "sales", MEDIA, "date", lift_tests=[{**row, "share_changed": 0.2}])._lift[0]
    want = pp.MMM(clean, "sales", MEDIA, "date", lift_tests=[row])._lift[0]
    scale = clean.social.mean() / national.social.mean()               # each model measures spend in its own average
    for k in ("src", "src_cf"):
        np.testing.assert_allclose(seen[k][1], want[k][1] * scale)


def test_share_changed_is_checked():
    national = _total(_brand(0)[0])
    row = {"channel": "social", "start": WINDOW[1], "end": WINDOW[2], "lift": -500, "se": 50}
    for bad in ({"factor": 0, "share_changed": 1}, {"factor": 0, "share_changed": 20}, {"factor": 0, "share_changed": 0},
                {"spend_change": -10, "share_changed": 0.2}):
        with pytest.raises(ValueError):
            pp.MMM(national, "sales", MEDIA, "date", lift_tests=[{**row, **bad}])
    with pytest.raises(ValueError, match="geos"):
        pp.GeoMMM(_brand(0)[0], "sales", MEDIA, "date", "region", lift_tests=[{**row, "factor": 0, "share_changed": 0.2}])
    loop = Loop(national, "sales", MEDIA, "date")
    loop.record_test(**row, factor=0, share_changed=0.2)
    assert loop.tests[0]["share_changed"] == 0.2


def test_unscaled_rows_warn():
    _, _, change, _, res, _ = _readout(0)
    for how in ({"spend_change": change}, {"factor": 0}):
        with pytest.warns(UserWarning, match="treated_share"):
            row = res.as_lift_test(*WINDOW, **how)
        assert row["lift"] == res.incremental


@pytest.mark.parametrize("bad", [
    {"factor": 0, "treated_share": 0}, {"factor": 0, "treated_share": 20}, {"factor": 0, "treated_share": float("nan")},
    {"treated_share": 0.2}, {"spend_change": -10, "treated_share": 0.2},
    {"factor": 0, "treated_share": 0.2, "geos": ["r01"]}])
def test_arguments_that_contradict_raise(bad):
    _, _, _, _, res, _ = _readout(0)
    with pytest.raises(ValueError):
        res.as_lift_test(*WINDOW, **bad)


def _misses(job):
    """Error in social's return, % of the truth, by how the test enters the model."""
    seed, multiple, routes = job
    df, treated, change, roas, res, before = _readout(seed, multiple)
    tested, rest = before[treated].sum(), before.drop(treated).sum()
    out = {"seed": seed, "multiple": multiple}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        if "untouched" in routes:
            row = res.as_lift_test(*WINDOW, factor=multiple, treated_share=tested / rest, data_has_test=False)
            out["untouched"] = _roas(_total(df[~df.region.isin(treated)]), row)
        if "national" in routes:
            row = res.as_lift_test(*WINDOW, factor=multiple, treated_share=tested / (tested + rest))
            out["national"] = _roas(_total(df), row)
        if "spend_change" in routes:
            out["spend_change"] = _roas(_total(df), res.as_lift_test(*WINDOW, spend_change=change))
    return {k: 100 * abs(v / roas - 1) if k in routes else v for k, v in out.items()}


def test_holdout_recovers_the_known_return():
    """National totals, first ten brands."""
    d = pd.DataFrame([_misses((seed, 0.0, ("national", "spend_change"))) for seed in range(10)])
    assert d.national.median() < 20
    assert d.national.median() < 0.7 * d.spend_change.median()


if __name__ == "__main__":
    ROUTES = ("untouched", "national", "spend_change")
    jobs = [(s, m, ROUTES) for s in range(int(sys.argv[1]) if len(sys.argv) > 1 else 100) for m in (0.0, 2.0, 3.0)]
    with Pool() as pool:
        print(pd.DataFrame(pool.map(_misses, jobs)).groupby("multiple")[list(ROUTES)].median().round(1).to_string())
