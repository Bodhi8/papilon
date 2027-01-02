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
"""Regional models when regions share shocks: do the ranges hold the true return?

Simulates brands sold in 12 regions over 156 weeks, with three channels whose effect
differs by region and a known return on each. ``--shared`` sets the share of weekly
noise, by variance, that hits all regions at once. Each brand is fitted three ways:

    regional   GeoMMM, every region's noise its own (the default)
    shared     GeoMMM(shared_shocks=True)
    national   MMM on the regional sales added up

    python benchmarks/geo_shared.py --brands 60 --shared 0.75 --first-seed 7000

Seeds 100 to 139 were used while writing the model; 7000 on were not.
"""
from __future__ import annotations

import argparse
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import papilon as pp

MEDIA, ROAS = ["search", "social", "video"], (0.5, 3.0)


def brand(seed, share, G=12, T=156, uneven=False):
    """Regional data and the true national return of each channel. With ``uneven`` the shared
    shock reaches regions with different strength."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-03", periods=T, freq="W-MON")
    size, t = rng.lognormal(0, 0.6, G), np.arange(T)
    load = np.sqrt(np.clip(share + (rng.uniform(-0.25, 0.2, G) if uneven else 0), 0, 0.95))
    noise = rng.normal(size=(T, 1)) * load + rng.normal(size=(T, G)) * np.sqrt(1 - load ** 2)
    phase, frames = rng.uniform(0, 2 * np.pi), []
    base = 1 + 0.15 * np.sin(2 * np.pi * t / 52.18 + phase) + rng.uniform(0, 0.2) * t / T
    pulse = {c: rng.gamma(2.0, 0.5, T) for c in MEDIA}
    shape = {c: (rng.uniform(0.1, 0.7), rng.uniform(0.6, 2.0), rng.uniform(*ROAS), rng.uniform(0.03, 0.08)) for c in MEDIA}
    made, spent = dict.fromkeys(MEDIA, 0.0), dict.fromkeys(MEDIA, 0.0)
    for g in range(G):
        level = 1000 * size[g]
        y, d = level * base * rng.uniform(0.9, 1.1), {"date": dates, "region": f"R{g:02d}"}
        for c in MEDIA:
            carry, half, roas, budget = shape[c]
            x = pulse[c] * rng.gamma(6.0, 1 / 6, T)
            w = carry ** np.arange(8)
            ad = np.convolve(x / x.mean(), w / w.sum())[:T]
            f = ad / (ad + half)
            spend = x / x.mean() * budget * level
            lift = f / f.sum() * spend.sum() * roas * max(rng.normal(1, 0.25), 0.1)
            y, d[c] = y + lift, spend
            made[c] += lift.sum(); spent[c] += spend.sum()
        d["sales"] = y + 0.06 * level * noise[:, g]
        frames.append(pd.DataFrame(d))
    return pd.concat(frames, ignore_index=True), {c: made[c] / spent[c] for c in MEDIA}


def one(args):
    seed, share, uneven = args
    df, truth = brand(seed, share, uneven=uneven)
    nat, out = df.groupby("date", as_index=False)[["sales", *MEDIA]].sum(), []
    for name, build in {
            "regional": lambda: pp.GeoMMM(df, "sales", MEDIA, "date", "region", seed=1),
            "shared": lambda: pp.GeoMMM(df, "sales", MEDIA, "date", "region", seed=1, shared_shocks=True),
            "national": lambda: pp.MMM(nat, "sales", MEDIA, "date", seed=1)}.items():
        t = time.perf_counter()
        m = build().fit()
        secs, r = time.perf_counter() - t, m.get_roi()
        found = float(m.shared_noise.mean()) if name == "shared" else np.nan
        for c in MEDIA:
            e = r.loc[c]
            out.append({"seed": seed, "model": name, "channel": c, "held": e.roas_p05 <= truth[c] <= e.roas_p95,
                        "error": abs(e.roas_mean - truth[c]), "width": e.roas_p95 - e.roas_p05,
                        "seconds": secs, "shared_found": found})
    return out


def summary(d):
    return d.groupby("model").agg(held=("held", "mean"), error=("error", "mean"), width=("width", "mean"),
                                  shared_found=("shared_found", "mean"), seconds=("seconds", "mean")).round(3)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--brands", type=int, default=60)
    ap.add_argument("--shared", type=float, default=0.75)
    ap.add_argument("--uneven", action="store_true")
    ap.add_argument("--first-seed", type=int, default=7000)
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    with Pool(a.jobs) as pool:
        rows = pool.map(one, [(a.first_seed + i, a.shared, a.uneven) for i in range(a.brands)], chunksize=1)
    print(f"{a.brands} brands, {a.shared:.0%} of noise shared{', unevenly' if a.uneven else ''}")
    print(summary(pd.DataFrame(sum(rows, []))).to_string())
