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
"""Placebo benchmark for geo experiment readouts.

Every placebo takes data from before any test, labels a random group of regions treated
for the last few periods and asks each engine for the lift. The truth is zero, so every
point of lift is error. The score per KPI is the root mean squared lift in percentage
points (the placebo error); lower is better.

Engines: Papilon's GeoLiftTest, Meta GeoLift 2.7.5 (augsynth, its defaults), Google
CausalImpact 1.4.1 (its defaults), Google Meridian GeoX 1.0.1 (its TBR point estimate)
and textbook difference in differences.

    python benchmarks/placebo_benchmark.py fetch      # public panels into benchmarks/placebo_benchmark_data
    python benchmarks/placebo_benchmark.py specs      # panels, placebo draws, dev/test split
    python benchmarks/placebo_benchmark.py python     # Papilon, GeoX, DiD
    Rscript benchmarks/placebo_benchmark_engines.R 1 N out.csv   # GeoLift, CausalImpact (rows 1..N)
    python benchmarks/placebo_benchmark.py score      # PLACEBO_BENCHMARK.md tables and placebo_benchmark_results.csv

Papilon's estimator was designed on the dev KPIs only (35% of KPIs, drawn before it was
written); the test KPIs were scored once, after its design was frozen.
"""
from __future__ import annotations

import glob
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("PLACEBO_BENCHMARK_DATA", HERE / "placebo_benchmark_data"))
WIN = {"D": 28, "W": 4, "Y": 3}        # test length: four weeks, or three years for annual data
MINPRE = {"D": 56, "W": 26, "Y": 12}   # shortest pre-period before the window


# ------------------------------------------------------------------ data
def fetch():
    """Public geo panels: GeoLift's sample, Meridian's simulated geo sets, Google's
    matched_markets and trimmed_match examples, CausalPy's Prop 99 and zipcode panels."""
    DATA.mkdir(parents=True, exist_ok=True)
    tmp = DATA / "_src"
    tmp.mkdir(exist_ok=True)
    git = [("facebookincubator/GeoLift-Legacy", "geolift"), ("google/matched_markets", "mm"),
           ("google/trimmed_match", "tm")]
    for repo, d in git:
        if not (tmp / d).exists():
            subprocess.run(["git", "clone", "-q", "--depth", "1", f"https://github.com/{repo}.git", str(tmp / d)], check=True)
    if not (tmp / "mer").exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse",
                        "https://github.com/google/meridian.git", str(tmp / "mer")], check=True)
        subprocess.run(["git", "-C", str(tmp / "mer"), "sparse-checkout", "set", "meridian/data"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "download", "--no-deps", "-q", "-d", str(tmp), "causalpy==0.9.0"], check=True)
    z = zipfile.ZipFile(glob.glob(str(tmp / "causalpy-*.whl"))[0])
    for n in ["california_prop99.csv", "zipcodes_data.csv"]:
        (DATA / n).write_bytes(z.read("causalpy/data/" + n))
    import shutil
    shutil.copy(tmp / "geolift/data/GeoLift_PreTest.rda", DATA)
    for f in glob.glob(str(tmp / "mer/meridian/data/simulated_data/csv/geo_*.csv")):
        shutil.copy(f, DATA)
    shutil.copy(tmp / "mm/matched_markets/csv/salesandcost.csv", DATA)
    shutil.copy(tmp / "tm/trimmed_match/example_datasets/example_data_for_design.csv", DATA)
    print("public panels in", DATA)


def _wide(df, t, g, y):
    return df.pivot_table(index=t, columns=g, values=y, aggfunc="sum").sort_index()


def public_panels() -> dict:
    import pyreadr
    P = {}
    pt = pyreadr.read_r(str(DATA / "GeoLift_PreTest.rda"))
    pt = pt[list(pt)[0]]
    P["geolift_pretest|Y"] = (_wide(pt, "date", "location", "Y"), "D")
    d = pd.read_csv(DATA / "example_data_for_design.csv")
    P["trimmed_match_design|response"] = (_wide(d, "date", "geo", "response"), "D")
    P["trimmed_match_design|cost"] = (_wide(d, "date", "geo", "cost"), "D")
    d = pd.read_csv(DATA / "salesandcost.csv")
    P["matched_markets|sales"] = (_wide(d, "date", "geo", "sales"), "D")
    for f in ["geo_all_channels", "geo_media", "geo_media_rf", "geo_full_funnel_data"]:
        d = pd.read_csv(DATA / f"{f}.csv")
        P[f"meridian_{f}|conversions"] = (_wide(d, "time", "geo", "conversions"), "W")
        d["revenue"] = d["conversions"] * d["revenue_per_conversion"]
        P[f"meridian_{f}|revenue"] = (_wide(d, "time", "geo", "revenue"), "W")
    P["prop99|cig_sales"] = (pd.read_csv(DATA / "california_prop99.csv").set_index("Year"), "Y")
    d = pd.read_csv(DATA / "zipcodes_data.csv")
    P["zipcodes|orders"] = (_wide(d, "date", "zipcode", "order_rate_true_no_treatment"), "D")
    for k, (w, f) in list(P.items()):
        w = w.loc[:, w.notna().all() & (w.sum() > 0)]
        P[k] = (w.astype(float), f)
    return P


def sim_kpi(seed):
    """Messy geo KPI panel. Fixed before Papilon's estimator was written. Log scale:
    region size + national season and drift + two regional factors with region loadings
    + region drift + AR(1) noise + rare shocks, then Poisson counts."""
    r = np.random.default_rng(seed)
    freq = r.choice(["D", "D", "W"])
    G = int(r.choice([12, 20, 40, 80, 150]))
    T = int(r.choice([120, 180, 365])) if freq == "D" else int(r.choice([78, 104, 156]))
    t = np.arange(T)
    per = 365.25 if freq == "D" else 52.18
    size = r.normal(np.log(r.choice([30, 300, 3000])), r.uniform(0.6, 1.4), G)
    nat = 0.15 * np.sin(2 * np.pi * t / per + r.uniform(0, 6)) + r.normal(0, 0.002, T).cumsum() * r.uniform(0, 1)
    if freq == "D":
        nat += r.normal(0, 0.12, 7)[t % 7]
    promo = np.zeros(T)
    promo[r.choice(T, max(1, T // 40), replace=False)] = r.uniform(0.1, 0.5, max(1, T // 40))
    promo = np.convolve(promo, np.exp(-np.arange(5) / 1.5))[:T]
    K = 2
    F = np.stack([0.1 * np.sin(2 * np.pi * t / (per / r.uniform(1, 4)) + r.uniform(0, 6))
                  + r.normal(0, 0.004, T).cumsum() for _ in range(K)], 1)
    load = r.normal(0, r.uniform(0.3, 1.5), (G, K))
    drift = r.normal(0, r.uniform(0.0005, 0.004), (T, G)).cumsum(0)
    ar = np.zeros((T, G))
    phi = r.uniform(0.0, 0.7)
    sd = r.uniform(0.03, 0.15)
    e = r.normal(0, sd, (T, G))
    for i in range(1, T):
        ar[i] = phi * ar[i - 1] + e[i]
    shocks = (r.random((T, G)) < 0.003) * r.normal(0, 0.6, (T, G))
    lam = np.exp(size[None, :] + nat[:, None] + promo[:, None] * r.uniform(0.5, 1.5, G)[None, :]
                 + F @ load.T + drift + ar + shocks)
    return pd.DataFrame(r.poisson(lam).astype(float)), freq


def all_panels() -> dict:
    P = public_panels()
    for i in range(40):
        w, f = sim_kpi(10_000 + i)
        P[f"sim_{i:02d}|kpi"] = (w.loc[:, w.sum() > 0], f)
    return P


def make_specs(P, reps, seed):
    rows = []
    for i, (k, (w, f)) in enumerate(P.items()):
        rng = np.random.default_rng(seed * 1000 + i)
        T, G = w.shape
        L = WIN[f]
        for r in range(reps):
            end = int(rng.integers(MINPRE[f] + L, T + 1))          # window = [end - L, end)
            nt = int(np.clip(round(rng.uniform(0.1, 0.4) * G), 2, G - 3))
            tr = np.sort(rng.choice(G, nt, replace=False))
            rows.append(dict(kpi=k, rep=r, end=end, L=L, treated=" ".join(map(str, tr))))
    return pd.DataFrame(rows)


def specs():
    P = all_panels()
    pub = {k: v for k, v in P.items() if not k.startswith("sim_")}
    sim = {k: v for k, v in P.items() if k.startswith("sim_")}
    sp = pd.concat([make_specs(pub, 200, 1), make_specs(sim, 100, 2)], ignore_index=True)
    out = DATA / "bench"
    out.mkdir(parents=True, exist_ok=True)
    for i, (k, (w, f)) in enumerate(P.items()):
        w.reset_index(drop=True).to_csv(out / f"panel_{i}.csv", index=False)
    pd.DataFrame({"kpi": list(P), "idx": range(len(P))}).to_csv(out / "kpis.csv", index=False)
    sp.to_csv(out / "specs.csv", index=False)
    dev = pd.Series(list(P)).sample(frac=0.35, random_state=11)
    pd.Series(sorted(dev)).to_csv(out / "dev_kpis.csv", index=False)
    print(len(sp), "placebos over", len(P), "KPIs")


# ------------------------------------------------------------------ engines
def split(w, s):
    Y = w.to_numpy(float)
    m = np.zeros(Y.shape[1], bool)
    m[list(map(int, s.treated.split()))] = True
    Y = Y[:s.end]
    pre, post = Y[:-s.L], Y[-s.L:]
    return pre[:, m], pre[:, ~m], post[:, m], post[:, ~m]


def _lift(actual_total, cf_total):
    return 100 * (actual_total - cf_total) / abs(cf_total)


def est_did(pt, pc, qt, qc):
    """Textbook two-by-two difference in differences on group means."""
    cf = pt.mean(1).mean() + (qc.mean(1).mean() - pc.mean(1).mean())
    return _lift(qt.mean(1).sum(), cf * qt.shape[0])


def est_geox(pt, pc, qt, qc):
    """Meridian GeoX 1.0.1 TBR point estimate, through the library's own regression."""
    import jax.numpy as jnp
    from meridian_geox.methodology import tbr
    a, b = tbr._fit_linear_regression(jnp.asarray(pc.mean(1)), jnp.asarray(pt.mean(1)))
    return _lift(qt.mean(1).sum(), (float(a) + float(b) * qc.mean(1)).sum())


def est_papilon_v1(pt, pc, qt, qc):
    """Papilon v1: ridge toward TBR only, frozen before any GeoLift or CausalImpact result was seen."""
    from papilon.experiment import counterfactual_total
    return _lift(qt.sum(), counterfactual_total(pt, pc, qc, model="ridge_tbr"))


def run_python():
    import papilon as pp
    from papilon.experiment import GeoLiftTest
    b = DATA / "bench"
    kp = pd.read_csv(b / "kpis.csv")
    sp = pd.read_csv(b / "specs.csv")
    panels = {k: pd.read_csv(b / f"panel_{i}.csv") for k, i in zip(kp.kpi, kp.idx)}
    rng = np.random.default_rng(5)
    t = GeoLiftTest.__new__(GeoLiftTest)          # the package's own readout, on array inputs
    t.penalty, t.n_placebos, t.n_backtests, t.model = None, 50, 12, "auto"
    rows = []
    for j, s in enumerate(sp.itertuples(), start=1):
        pt, pc, qt, qc = split(panels[s.kpi], s)
        t.L = s.L
        lift, half, _, model, *_ = t._readout(pt, pc, qt, qc, rng)
        rows.append({"row": j, "papilon": lift, "papilon_low": lift - half, "papilon_high": lift + half,
                     "papilon_model": model, "papilon_v1": est_papilon_v1(pt, pc, qt, qc),
                     "geox": est_geox(pt, pc, qt, qc), "did": est_did(pt, pc, qt, qc)})
    pd.DataFrame(rows).to_csv(b / "py_results.csv", index=False)
    print("Papilon", pp.__version__, len(rows), "placebos")


# ------------------------------------------------------------------ scoring
ENGINES = {"papilon": "Papilon GeoLiftTest", "papilon_v1": "Papilon, ridge toward TBR only (v1)", "geolift": "Meta GeoLift 2.7.5", "geox": "Google Meridian GeoX 1.0.1 (TBR)",
           "causalimpact": "Google CausalImpact 1.4.1", "did": "Difference in differences"}


def mri(x):
    return float(np.sqrt(np.mean(np.square(x))))


def load_results():
    b = DATA / "bench"
    sp = pd.read_csv(b / "specs.csv")
    sp["row"] = np.arange(1, len(sp) + 1)
    py = pd.read_csv(b / "py_results.csv")
    r = pd.concat([pd.read_csv(f) for f in glob.glob(str(b / "r_results*.csv"))]).drop_duplicates("row")
    df = sp.merge(py, on="row").merge(r, on="row")
    dev = set(pd.read_csv(b / "dev_kpis.csv").iloc[:, 0])
    df["split"] = np.where(df.kpi.isin(dev), "dev", "test")
    df["source"] = np.where(df.kpi.str.startswith("sim_"), "simulated", "public")
    return df


def summarize(df, engines=None):
    """The benchmark's numbers for one set of placebos: average and median KPI error, head to head."""
    engines = engines or [e for e in ENGINES if e in df]
    k = df.groupby("kpi")[engines].agg(mri)
    rows = []
    noisy = k["did"] >= k["did"].quantile(0.75)
    for e in engines:
        rows.append({"engine": ENGINES[e], "average_error": k[e].mean(), "median_error": k[e].median(),
                     "p90_error": k[e].quantile(0.9), "noisiest_quarter": k.loc[noisy, e].mean(),
                     "bias": df[e].mean(), "papilon_lower_on": (k["papilon"] < k[e]).mean() if e != "papilon" else np.nan,
                     "kpis": len(k), "placebos": int(df[e].notna().sum())})
    return pd.DataFrame(rows).sort_values("average_error"), k


def score():
    df = load_results()
    df.to_csv(HERE / "placebo_benchmark_results.csv", index=False)
    out = {}
    for name, sub in [("all", df), ("test", df[df.split == "test"]), ("public", df[df.source == "public"]),
                      ("simulated", df[df.source == "simulated"])]:
        out[name] = summarize(sub)
    out["coverage"] = ((df.papilon_low <= 0) & (df.papilon_high >= 0)).groupby(df.split).mean()
    out["model_share"] = df.papilon_model.value_counts(normalize=True)
    return df, out
if __name__ == "__main__":
    {"fetch": fetch, "specs": specs, "python": run_python,
     "score": lambda: print(score()[1]["all"][0].round(2).to_string(index=False))}[sys.argv[1]]()
