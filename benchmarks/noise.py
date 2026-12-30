"""How honest are the 90% ranges when unmeasured demand carries over from week to week?

One hundred simulated brands from tests/test_regional_lift_test.py (30 regions, 116 weeks, budgets that follow
demand the model never sees). Each is fitted on national totals with noise="independent" and noise="ar1", with
no lift test and with a six-week stop in 6 regions. Scores social's return on ad spend against the truth.

Usage: python -m benchmarks.noise 100     (600 fits, about 15 minutes on two cores)
"""
from __future__ import annotations

import sys
from multiprocessing import Pool

import pandas as pd

import papilon as pp
from tests.test_regional_lift_test import COOL, MEDIA, WINDOW, _brand, _readout, _total


def one_brand(seed):
    out = []
    for test in ("no test", "full stop"):
        if test == "no test":
            df, _, _, roas = _brand(seed)
            rows = None
        else:
            df, treated, _, roas, res, before = _readout(seed)
            share = before[treated].sum() / before.sum()
            rows = [{**res.as_lift_test(*WINDOW, factor=0, treated_share=share), "readout": COOL}]
        for noise in ("independent", "ar1"):
            m = pp.MMM(_total(df), "sales", MEDIA, "date", lift_tests=rows, noise=noise, seed=1).fit()
            r = m.get_roi().loc["social"]
            out.append({"test": test, "noise": noise, "carried_over": m.noise_autocorrelation,
                        "error_pct": 100 * abs(r.roas_mean / roas - 1), "width_pct": 100 * (r.roas_p95 - r.roas_p05) / roas,
                        "held": 100.0 * (r.roas_p05 <= roas <= r.roas_p95)})
    return out


if __name__ == "__main__":
    with Pool() as pool:
        d = pd.DataFrame(sum(pool.map(one_brand, range(int(sys.argv[1]) if len(sys.argv) > 1 else 100)), []))
    print(d.groupby(["test", "noise"]).agg(carried_over=("carried_over", "median"), error_pct=("error_pct", "median"),
                                           width_pct=("width_pct", "median"), held=("held", "mean")).round(2).to_string())
