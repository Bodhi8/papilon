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
"""The monthly Papilon benchmark.

Every month the leaderboard entries are scored on three sets of simulated brands with
known returns, and the results are appended to ``history.jsonl``:

    fixed     the leaderboard's own brands (seed 7, three tracks). Never changes, so a
              drop here is a regression in Papilon, not a harder month.
    fresh     new brands on the same three tracks, from a seed drawn at run time. The
              code under test is fixed (its commit is recorded) before the seed exists,
              so nothing can be tuned to these brands in advance.
    scenario  the month's stress scenario, also on a fresh seed (see SCHEDULE).
    outside   brands from each generator registered in OUTSIDE (none yet).

    python benchmarks/monthly.py                  # this month, 16 brands per track
    python benchmarks/monthly.py --worlds 2 --dry-run

``MONTHLY.md`` is regenerated from the whole history after each run. A model change
counts as an improvement only if it helps the fresh and scenario sets without losing
ground on the fixed set; ``regressions()`` flags a drop of more than five points.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import secrets
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from leaderboard import ENTRIES, TRACKS, summarize  # noqa: E402

HISTORY = HERE / "history.jsonl"
REPORT = HERE / "MONTHLY.md"
FIXED_SEED = 7
TRACK_NOTES = {"standard": "search spend follows demand",
               "hard": "unobserved launches, creative wear-out",
               "s_curve": "S-shaped response curves"}

# Stress scenarios: name -> (marketing_worlds keyword arguments, one-line description).
# A scenario that needs generator work in PyCausalSim is added here when that ships.
SCENARIOS = {
    "competitor": ({"competitor": True},
                   "unobserved competitor campaigns depress demand while the brand raises display spend"),
    "competitor_hard": ({"competitor": True, "hard": True},
                        "competitor campaigns on top of unobserved launches and creative wear-out"),
}
# Month -> scenario. Months without an entry rerun the most recent scheduled scenario.
SCHEDULE = {
    "2027-01": "competitor",
    "2027-02": "competitor_hard",
}

# Outside generators: name -> callable(n_worlds, seed) returning an object with the
# MarketingWorlds interface that pycausalsim.futures.grade uses (n, channels, target,
# controls, frame(i), truth(i), and optionally steady_sales / best_plan for plan scores).
# Empty until one is chosen. Its brands become a fourth set, scored the same way.
OUTSIDE: dict = {}

# Scored on every set. The baseline stays in so a month's difficulty is visible.
MONTHLY_ENTRIES = ["Papilon, defaults", "Papilon 1.1 defaults, concave curves",
                   "Least squares, fixed adstock"]
# The entry tracked over time. Runs before 1.2 recorded it as "Papilon 1.0, defaults".
DEFAULT_ENTRY = "Papilon, defaults"
DEFAULT_ALIASES = (DEFAULT_ENTRY, "Papilon 1.0, defaults")


def _default_of(entries: dict):
    for name in DEFAULT_ALIASES:
        if name in entries:
            return entries[name]
    return None


def scenario_for(month: str) -> str:
    past = [m for m in sorted(SCHEDULE) if m <= month]
    return SCHEDULE[past[-1]] if past else SCHEDULE[min(SCHEDULE)]


def _job(job):
    set_name, label, kwargs, seed, entry, i = job
    from pycausalsim.futures import grade, marketing_worlds
    if set_name == "outside":
        worlds = OUTSIDE[label](60, seed)
    else:
        worlds = marketing_worlds(60, seed=seed, **kwargs)
    g = grade(ENTRIES[entry][0], worlds, ids=[i])
    return set_name, label, entry, g.to_dict("records")


def build_jobs(month: str, seed: int, n_worlds: int) -> list:
    jobs = []
    for entry in MONTHLY_ENTRIES:
        for track, kw in TRACKS.items():
            jobs += [("fixed", track, kw, FIXED_SEED, entry, i) for i in range(n_worlds)]
            jobs += [("fresh", track, kw, seed, entry, i) for i in range(n_worlds)]
        name = scenario_for(month)
        jobs += [("scenario", name, SCENARIOS[name][0], seed + 1, entry, i) for i in range(n_worlds)]
        for gen in OUTSIDE:
            jobs += [("outside", gen, {}, seed + 2, entry, i) for i in range(n_worlds)]
    return jobs


def run(month: str, seed: int, n_worlds: int, n_jobs: int) -> dict:
    out: dict = {}
    with Pool(n_jobs) as pool:
        for set_name, label, entry, recs in pool.imap_unordered(_job, build_jobs(month, seed, n_worlds)):
            out.setdefault(set_name, {}).setdefault(label, {}).setdefault(entry, []).extend(recs)
    import papilon
    import pycausalsim
    return {
        "month": month,
        "run_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "commit": _commit(),
        "papilon": papilon.__version__,
        "pycausalsim": pycausalsim.__version__,
        "fresh_seed": seed,
        "brands_per_track": n_worlds,
        "scenario": scenario_for(month),
        "sets": {s: {lab: {e: summarize(pd.DataFrame(r)) for e, r in by_entry.items()}
                     for lab, by_entry in labs.items()} for s, labs in out.items()},
    }


def _commit() -> str:
    sha = os.environ.get("GITHUB_SHA")
    if sha:
        return sha
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def load_history(path: Path = HISTORY) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def regressions(history: list[dict], tol: float = 0.05) -> list[str]:
    """Fixed-set drops of more than ``tol`` in Papilon's defaults between the last two runs, in words."""
    if len(history) < 2:
        return []
    prev, last = history[-2]["sets"].get("fixed", {}), history[-1]["sets"].get("fixed", {})
    notes = []
    for track in last:
        a, b = _default_of(prev.get(track, {})), _default_of(last[track])
        if not a or not b:
            continue
        if b["coverage_90"] < a["coverage_90"] - tol:
            notes.append(f"{track}: 90% coverage fell from {a['coverage_90']:.0%} to {b['coverage_90']:.0%}")
        if b["plan_lost_money"] > a["plan_lost_money"] + tol:
            notes.append(f"{track}: plans losing money rose from {a['plan_lost_money']:.0%} "
                         f"to {b['plan_lost_money']:.0%}")
    return notes


def render(history: list[dict]) -> str:
    lines = ["# Monthly Papilon benchmark", "",
             "Each month the leaderboard entries are scored on simulated brands with known returns: the",
             "leaderboard's fixed brands, fresh brands drawn from a new seed after the code is fixed, and",
             "the month's stress scenario. Run by `.github/workflows/monthly-benchmark.yml`; method in",
             "`benchmarks/monthly.py`.", ""]
    if not history:
        return "\n".join(lines + ["No runs yet.", ""])
    last = history[-1]
    lines += [f"Latest run: {last['month']} (Papilon {last['papilon']}, PyCausalSim {last['pycausalsim']}, "
              f"{last['brands_per_track']} brands per track, fresh seed {last['fresh_seed']}, "
              f"commit `{last['commit'][:7]}`).", ""]
    flags = regressions(history)
    if flags:
        lines += ["**Regression on the fixed brands since the previous run:** " + "; ".join(flags) + ".", ""]

    lines += ["## Papilon defaults over time", "",
              "| Month | Set | Track | 90% range holds the truth | Plans that lost money | Best gain captured |",
              "|---|---|---|---|---|---|"]
    for run_ in history:
        for set_name in ("fixed", "fresh", "scenario", "outside"):
            for label, entries in run_["sets"].get(set_name, {}).items():
                s = _default_of(entries)
                if s:
                    lines.append(f"| {run_['month']} | {set_name} | {label} | {s['coverage_90']:.0%} | "
                                 f"{s['plan_lost_money']:.0%} | {s['plan_capture']:.0%} |")
    lines.append("")

    lines += [f"## All entries, {last['month']}", ""]
    for set_name in ("fixed", "fresh", "scenario", "outside"):
        for label, entries in last["sets"].get(set_name, {}).items():
            note = TRACK_NOTES.get(label) or SCENARIOS.get(label, (None, ""))[1] or f"brands from {label}"
            lines += [f"### {set_name}: {label}", "", note[:1].upper() + note[1:] + ".", "",
                      "| Entry | 90% range holds the truth | ROAS error | Bias | Best gain captured | Plans that lost money |",
                      "|---|---|---|---|---|---|"]
            for e, s in sorted(entries.items(), key=lambda kv: -kv[1]["plan_capture"]):
                lines.append(f"| {e} | {s['coverage_90']:.0%} | {s['abs_error']:.2f} | {s['bias']:+.2f} | "
                             f"{s['plan_capture']:.0%} | {s['plan_lost_money']:.0%} |")
            lines.append("")
    lines += ["Simulated brands are kinder than real data in ways the generator does not capture. A good",
              "score here is necessary, not sufficient.", ""]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--month", default=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m"))
    ap.add_argument("--seed", type=int, default=None, help="fresh-brand seed; drawn at run time if omitted")
    ap.add_argument("--worlds", type=int, default=16)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--dry-run", action="store_true", help="print the result; write nothing")
    a = ap.parse_args(argv)
    seed = a.seed if a.seed is not None else secrets.randbelow(2**31 - 2)
    result = run(a.month, seed, a.worlds, a.jobs)
    if a.dry_run:
        print(json.dumps(result, indent=2))
        return result
    history = [h for h in load_history() if h["month"] != a.month] + [result]
    HISTORY.write_text("".join(json.dumps(h) + "\n" for h in history))
    REPORT.write_text(render(history))
    print(REPORT.read_text())
    return result


if __name__ == "__main__":
    main()
