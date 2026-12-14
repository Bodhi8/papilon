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
"""Synthetic marketing data with a known ground truth, for testing MMMs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .mmm.transforms import delayed_adstock, geometric_adstock, hill

__all__ = ["make_synthetic_mmm", "make_synthetic_geo_mmm", "make_synthetic_mediated_mmm"]

CHANNELS = ["paid_search", "paid_social", "online_video", "display"]
TRUTH = {
    "paid_search": {"adstock": "geometric", "alpha": 0.20, "half_sat": 40.0, "beta": 90.0},
    "paid_social": {"adstock": "geometric", "alpha": 0.45, "half_sat": 55.0, "beta": 160.0},
    "online_video": {"adstock": "delayed", "alpha": 0.60, "peak": 2.0, "half_sat": 70.0, "beta": 220.0},
    "display": {"adstock": "geometric", "alpha": 0.30, "half_sat": 35.0, "beta": 45.0},
}
BASE = {"intercept": 600.0, "trend_per_year": 40.0, "season_amp": 90.0,
        "price_elasticity": -350.0, "promo_lift": 120.0, "noise_sd": 30.0}


def _effect(x, p, l_max):
    ad = (delayed_adstock(x, p["alpha"], p["peak"], l_max) if p["adstock"] == "delayed"
          else geometric_adstock(x, p["alpha"], l_max))
    return p["beta"] * hill(ad, p["half_sat"])


def make_synthetic_mmm(n_weeks: int = 156, seed: int = 2026, l_max: int = 8):
    """Weekly sales for a brand running four digital channels, with the truth that generated it.

    Spend and sales are in $ thousands. Paid search spend follows seasonal demand
    (mild confounding), online video runs in flights and peaks two weeks after
    spend, and price and promotions move sales independently of media.

    Returns
    -------
    df : DataFrame with date, spend per channel, price_index, promo and sales.
    truth : dict with the generating parameters and, per channel, true ROAS,
        marginal ROAS and share of sales.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_weeks)
    dates = pd.date_range("2023-01-02", periods=n_weeks, freq="W-MON")
    season = np.sin(2 * np.pi * t / 52.18) + 0.5 * np.sin(4 * np.pi * t / 52.18)

    spend = {
        "paid_search": np.clip(30 + 8 * season + rng.normal(0, 7, n_weeks), 5, None),
        "paid_social": np.clip(rng.gamma(4.0, 12.0, n_weeks), 0, None),
    }
    on = (t % 10) < 4
    spend["online_video"] = np.where(on, rng.uniform(60, 140, n_weeks), rng.uniform(0, 10, n_weeks))
    spend["display"] = np.where(rng.random(n_weeks) < 0.8, rng.uniform(10, 45, n_weeks), 0.0)

    price_index = 1.0 + 0.04 * np.sin(2 * np.pi * t / 26) + rng.normal(0, 0.015, n_weeks)
    promo = (rng.random(n_weeks) < 0.12).astype(int)
    base = (BASE["intercept"] + BASE["trend_per_year"] * t / 52.18 + BASE["season_amp"] * season
            + BASE["price_elasticity"] * (price_index - 1.0) + BASE["promo_lift"] * promo)
    contrib = {c: _effect(spend[c], TRUTH[c], l_max) for c in CHANNELS}
    sales = base + sum(contrib.values()) + rng.normal(0, BASE["noise_sd"], n_weeks)

    df = pd.DataFrame({"date": dates, **{c: np.round(spend[c], 2) for c in CHANNELS},
                       "price_index": np.round(price_index, 4), "promo": promo,
                       "sales": np.round(sales, 2)})
    summary = {}
    for c in CHANNELS:
        s = spend[c].sum()
        bumped = _effect(spend[c] * 1.01, TRUTH[c], l_max).sum()
        summary[c] = {"spend_total": float(s), "contribution_total": float(contrib[c].sum()),
                      "roas": float(contrib[c].sum() / s),
                      "marginal_roas": float((bumped - contrib[c].sum()) / (0.01 * s)),
                      "share_of_sales": float(contrib[c].sum() / sales.sum())}
    summary["baseline_share"] = float(base.sum() / sales.sum())
    truth = {"channels": TRUTH, "base": BASE, "l_max": l_max, "seed": seed, "summary": summary}
    return df, truth


def make_synthetic_geo_mmm(n_geos: int = 8, n_weeks: int = 156, seed: int = 2026, l_max: int = 8):
    """Weekly sales and spend for ``n_geos`` regions of different sizes, with the truth that generated them.

    Three channels share carryover and curve shapes across regions; each region's
    effect size is the pooled effect times a regional factor (log-normal, sd 0.25).
    Regions plan spend separately, which is what lets a geo model separate channels.

    Returns a long DataFrame (date, region, search, social, video, sales) and a dict
    with the pooled parameters, each region's effects and the true national and
    regional ROAS.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_weeks)
    dates = pd.date_range("2023-01-02", periods=n_weeks, freq="W-MON")
    season = np.sin(2 * np.pi * t / 52.18)
    media = ["search", "social", "video"]
    shared = {"search": {"alpha": 0.2, "half_sat": 0.9, "mu": 0.12},
              "social": {"alpha": 0.45, "half_sat": 1.1, "mu": 0.18},
              "video": {"alpha": 0.6, "half_sat": 1.3, "mu": 0.25}}
    rows, regional, num, den = [], {}, np.zeros(3), np.zeros(3)
    for g in range(n_geos):
        size = rng.uniform(0.5, 3.0)
        base = 600 * size * (1 + 0.1 * season) + 20 * size * t / 52.18
        sales = base.copy()
        spend, eff_g = {}, {}
        for j, c in enumerate(media):
            x = size * 40 * rng.gamma(4, 1, n_weeks) / 4 * (1 + 0.3 * np.sin(2 * np.pi * t / 26 + rng.uniform(0, 6)))
            ad = geometric_adstock(x / x.mean(), shared[c]["alpha"], l_max)
            b = shared[c]["mu"] * np.exp(rng.normal(0, 0.25))
            eff = b * hill(ad, shared[c]["half_sat"]) * base.mean()
            spend[c], eff_g[c] = x, b
            sales += eff
            num[j] += eff.sum(); den[j] += x.sum()
            regional.setdefault(f"r{g}", {})[c] = {"beta": float(b), "roas": float(eff.sum() / x.sum())}
        sales += rng.normal(0, 0.03 * base.mean(), n_weeks)
        rows.append(pd.DataFrame({"date": dates, "region": f"r{g}", **{c: np.round(spend[c], 2) for c in media},
                                  "sales": np.round(sales, 2)}))
    truth = {"shared": shared, "regional": regional,
             "national_roas": {c: float(num[j] / den[j]) for j, c in enumerate(media)}}
    return pd.concat(rows, ignore_index=True), truth


MEDIATED = {
    "tv_to_search": {"adstock": "geometric", "alpha": 0.50, "half_sat": 60.0, "beta": 40.0},
    "tv": {"adstock": "geometric", "alpha": 0.50, "half_sat": 70.0, "beta": 100.0},
    "paid_social": {"adstock": "geometric", "alpha": 0.40, "half_sat": 50.0, "beta": 120.0},
    "paid_search": {"adstock": "geometric", "alpha": 0.20, "half_sat": 40.0, "beta": 60.0},
    "search_to_sales": 2.0,
}


def make_synthetic_mediated_mmm(n_weeks: int = 156, seed: int = 2026, l_max: int = 8):
    """Weekly sales where part of TV's effect runs through branded search, with the truth.

    TV runs in flights that grow with the season and raises branded search volume
    (an index near 100), which raises sales; TV also moves sales directly. Paid
    search spend follows branded search volume, as it does when search budgets are
    not capped, so search volume is also a confounder for paid search. Paid social
    has a direct effect only. Spend and sales are in $ thousands.

    The truth is each channel's effect with every other channel's spend held as it
    ran: TV's total effect is its direct effect plus the change in sales that follows
    from the change it made in branded search.

    Returns
    -------
    df : DataFrame with date, tv, paid_social, paid_search, branded_search and sales.
    truth : dict with the generating parameters and, per channel, the true
        contribution and ROAS; for TV also the direct and indirect parts and the
        share of its effect that runs through branded search.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_weeks)
    dates = pd.date_range("2023-01-02", periods=n_weeks, freq="W-MON")
    season = np.sin(2 * np.pi * t / 52.18)
    on = (t % 8) < 3
    tv = np.where(on, rng.uniform(60, 110, n_weeks) * (1 + 0.5 * season), rng.uniform(0, 4, n_weeks))
    social = rng.gamma(4.0, 10.0, n_weeks)

    shock = np.zeros(n_weeks)                       # organic interest: persistent, unrelated to media
    e = rng.normal(0, 5.0, n_weeks)
    for i in range(n_weeks):
        shock[i] = (0.5 * shock[i - 1] if i else 0.0) + e[i]
    tv_q = _effect(tv, MEDIATED["tv_to_search"], l_max)
    query = 100 * (1 + 0.15 * season) + 3.0 * t / 52.18 + tv_q + shock
    search = 0.3 * query * np.exp(rng.normal(0, 0.2, n_weeks))

    g = MEDIATED["search_to_sales"]
    base = 500 + 30 * t / 52.18 + 80 * season
    direct = {"tv": _effect(tv, MEDIATED["tv"], l_max),
              "paid_social": _effect(social, MEDIATED["paid_social"], l_max),
              "paid_search": _effect(search, MEDIATED["paid_search"], l_max)}
    sales = base + g * query + sum(direct.values()) + rng.normal(0, 25.0, n_weeks)

    df = pd.DataFrame({"date": dates, "tv": np.round(tv, 2), "paid_social": np.round(social, 2),
                       "paid_search": np.round(search, 2), "branded_search": np.round(query, 3),
                       "sales": np.round(sales, 2)})
    indirect = g * tv_q.sum()
    summary = {c: {"spend_total": float(s.sum()), "contribution_total": float(direct[c].sum()),
                   "roas": float(direct[c].sum() / s.sum())}
               for c, s in (("tv", tv), ("paid_social", social), ("paid_search", search))}
    summary["tv"] |= {"direct": float(direct["tv"].sum()), "indirect": float(indirect),
                      "contribution_total": float(direct["tv"].sum() + indirect),
                      "roas": float((direct["tv"].sum() + indirect) / tv.sum()),
                      "share_indirect": float(indirect / (direct["tv"].sum() + indirect)),
                      "search_volume_from_tv": float(tv_q.sum())}
    truth = {"parameters": MEDIATED, "l_max": l_max, "seed": seed, "summary": summary}
    return df, truth
