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
"""How much history does choosing the curve shape need?

Fits the leaderboard's simulated brands (seed 7, three tracks) on their most recent 80, 104
and 156 weeks, once with concave curves and once with the curve shape chosen by the data,
and scores both against the true returns of the weeks the model saw. The brands are the
same at every length: only the start of the data moves.

    python benchmarks/shape_history.py --worlds 60 --jobs 2     # about an hour on two cores

Writes ``SHAPE_HISTORY.md`` next to this file. This is the evidence for the three-year rule
in ``MMM.compare_carryover(shape="auto")``.
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from leaderboard import FAMILIES, TRACKS, summarize  # noqa: E402

WEEKS = (80, 104, 156)
SHAPES = {"keep": "concave", "choose": "chosen"}
_CACHE: dict = {}


class LastWeeks:
    """The same brands seen through their last ``weeks`` weeks, with true returns for that window."""

    def __init__(self, worlds, weeks):
        self._w, self._weeks, self._window_roas = worlds, weeks, {}
        sales = worlds.run["sales"][-weeks:]
        for c in worlds.channels:
            off = dict(worlds.params)
            off[f"x_{c}"] = off[f"x_{c}"].copy()
            off[f"x_{c}"][:, -weeks:] = 0
            lost = (sales - worlds._sim(off)["sales"][-weeks:]).sum(axis=0)
            self._window_roas[c] = lost / worlds.run[f"spend_{c}"][-weeks:].sum(axis=0)

    def __getattr__(self, name):
        return getattr(self.__dict__["_w"], name)

    def frame(self, i):
        return self._w.frame(i).iloc[-self._weeks:].reset_index(drop=True)

    def truth(self, i):
        t = self._w.truth(i)
        for c in self._w.channels:
            t["channels"][c]["roas"] = float(self._window_roas[c][i])
        return t


def _worlds(track, weeks):
    from pycausalsim.futures import marketing_worlds
    if (track, weeks) not in _CACHE:
        _CACHE[track, weeks] = LastWeeks(marketing_worlds(60, seed=7, **TRACKS[track]), weeks)
    return _CACHE[track, weeks]


def one(job):
    i, track, weeks, shape = job
    import papilon as pp
    from pycausalsim.futures import grade
    picked = {}

    def estimator(df, info):
        ch = info["media"]
        m = pp.MMM(df, target=info["target"], media=ch, date_col=info["date_col"], controls=info["controls"], seed=11)
        m.compare_carryover(FAMILIES, shape=shape)
        picked["s_curve"] = max(m.family_probabilities, key=m.family_probabilities.get).endswith(", s_curve")
        roi = m.get_roi()
        return {"roas": {c: tuple(roi.loc[c, ["roas_mean", "roas_p05", "roas_p95"]]) for c in ch},
                "plan": m.optimize_budget(info["total"])["optimal_spend"].to_numpy()}

    rows = grade(estimator, _worlds(track, weeks), ids=[i])
    return {"world": i, "track": track, "weeks": weeks, "shape": shape, **picked,
            "rows": json.loads(rows.to_json(orient="records", double_precision=10))}


def render(records) -> str:
    n = len({r["world"] for r in records})
    lines = ["# How much history choosing the curve shape needs", "",
             f"{n} simulated brands per track, fitted on their most recent 80, 104 and 156 weeks. Each cell reads:",
             "concave curves, then the curve shape chosen by the data. The brackets hold a 90% bootstrap interval",
             "for the change in coverage, in points, resampling brands. Method and rerun command:",
             "`benchmarks/shape_history.py`.", "",
             "| Track | Weeks | 90% range holds the truth | ROAS error | Best gain captured | Plans that lost money "
             "| S-curve picked |", "|---|---|---|---|---|---|---|"]
    rng = np.random.default_rng(0)
    for track in TRACKS:
        for weeks in WEEKS:
            by = {s: sorted((r for r in records if (r["track"], r["weeks"], r["shape"]) == (track, weeks, s)),
                            key=lambda r: r["world"]) for s in SHAPES}
            a, b = (summarize(pd.concat([pd.DataFrame(r["rows"]) for r in by[s]])) for s in SHAPES)
            cov = np.array([[np.mean([x["covered"] for x in r["rows"]]) for r in by[s]] for s in SHAPES])
            lo, hi = 100 * np.quantile((cov[1] - cov[0])[rng.integers(0, n, (5000, n))].mean(axis=1), [0.05, 0.95])
            lost = [round(x["plan_lost_money"] * n) for x in (a, b)]
            lines.append(f"| {track} | {weeks} | {a['coverage_90']:.0%} to {b['coverage_90']:.0%} [{lo:+.0f}, {hi:+.0f}] "
                         f"| {a['abs_error']:.2f} to {b['abs_error']:.2f} | {a['plan_capture']:.0%} to "
                         f"{b['plan_capture']:.0%} | {lost[0]} to {lost[1]} of {n} "
                         f"| {sum(r['s_curve'] for r in by['choose'])} of {n} |")
    return "\n".join(lines) + "\n"


NOTES = """
No standard brand has an S-curve, so every one picked on that track is a mistake. The mistakes are
common on 80 and 104 weeks and make the ranges too narrow. On S-curve brands the returns are more
accurate with the shape chosen at every length, but plans that lose money do not become rarer until
156 weeks. That is why `compare_carryover` chooses the shape by default only from three years of data.

Lengths between 104 and 156 weeks were not tested, so the point where the choice starts to pay could be
lower than the rule. Daily and monthly data and regional models were not tested either.
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--worlds", type=int, default=60)
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    jobs = [(i, t, w, s) for i in range(a.worlds) for t in TRACKS for w in WEEKS for s in SHAPES]
    with Pool(a.jobs) as pool:
        records = list(pool.imap_unordered(one, jobs))
    text = render(records) + NOTES
    (HERE / "SHAPE_HISTORY.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
