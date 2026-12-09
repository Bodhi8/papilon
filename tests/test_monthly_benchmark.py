"""The monthly benchmark's bookkeeping: schedule, job list, regression flags, report.

These run without PyCausalSim and without fitting any model.
"""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "monthly", Path(__file__).resolve().parents[1] / "benchmarks" / "monthly.py")
monthly = importlib.util.module_from_spec(spec)
spec.loader.exec_module(monthly)


def _summary(cov, lost, cap=0.4):
    return {"brands": 16, "coverage_90": cov, "abs_error": 0.3, "bias": 0.1,
            "plan_capture": cap, "plan_lost_money": lost}


def _run(month, cov, lost):
    s = {monthly.DEFAULT_ENTRY: _summary(cov, lost),
         "Least squares, fixed adstock": _summary(0.45, 0.5, -0.2)}
    return {"month": month, "run_at": "2027-01-02T10:23:00+00:00", "commit": "abc1234def",
            "papilon": "1.1.0", "pycausalsim": "0.7.0", "fresh_seed": 123, "brands_per_track": 16,
            "scenario": "competitor",
            "sets": {"fixed": {"standard": s, "hard": s}, "fresh": {"standard": s},
                     "scenario": {"competitor": s}}}


def test_every_scheduled_scenario_exists():
    assert set(monthly.SCHEDULE.values()) <= set(monthly.SCENARIOS)


def test_scenario_for_month_carries_forward():
    first = min(monthly.SCHEDULE)
    assert monthly.scenario_for(first) == monthly.SCHEDULE[first]
    assert monthly.scenario_for("2099-12") == monthly.SCHEDULE[max(monthly.SCHEDULE)]
    assert monthly.scenario_for("2000-01") == monthly.SCHEDULE[first]


def test_jobs_cover_every_set_track_and_entry():
    jobs = monthly.build_jobs("2027-01", seed=99, n_worlds=2)
    sets = {(j[0], j[1]) for j in jobs}
    for track in monthly.TRACKS:
        assert ("fixed", track) in sets and ("fresh", track) in sets
    assert ("scenario", monthly.scenario_for("2027-01")) in sets
    assert all(j[3] == monthly.FIXED_SEED for j in jobs if j[0] == "fixed")
    assert all(j[3] == 99 for j in jobs if j[0] == "fresh")
    assert {j[4] for j in jobs} == set(monthly.MONTHLY_ENTRIES)
    assert set(monthly.MONTHLY_ENTRIES) <= set(monthly.ENTRIES)


def test_regressions_flag_drops_on_fixed_brands_only():
    assert monthly.regressions([_run("2027-01", 0.98, 0.0)]) == []
    same = [_run("2027-01", 0.98, 0.0), _run("2027-02", 0.96, 0.03)]
    assert monthly.regressions(same) == []
    worse = [_run("2027-01", 0.98, 0.0), _run("2027-02", 0.90, 0.12)]
    flags = monthly.regressions(worse)
    assert any("coverage fell from 98% to 90%" in f for f in flags)
    assert any("losing money rose from 0% to 12%" in f for f in flags)


def test_report_lists_each_month_and_flags_regressions(tmp_path):
    hist = [_run("2027-01", 0.98, 0.0), _run("2027-02", 0.90, 0.12)]
    text = monthly.render(hist)
    assert "| 2027-01 | fixed | standard | 98% | 0% |" in text
    assert "| 2027-02 | fixed | standard | 90% | 12% |" in text
    assert "Regression on the fixed brands" in text
    assert "commit `abc1234`" in text
    assert "\u2014" not in text and "\u2013" not in text
    assert monthly.render([]).endswith("No runs yet.\n")


def test_history_round_trip(tmp_path):
    import json
    path = tmp_path / "history.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in [_run("2027-01", 0.98, 0.0)]))
    assert monthly.load_history(path)[0]["month"] == "2027-01"
    assert monthly.load_history(tmp_path / "missing.jsonl") == []


def test_default_entry_is_found_under_its_pre_1_2_name():
    old = _run("2026-12", 0.98, 0.0)
    old["sets"]["fixed"] = {t: {("Papilon 1.0, defaults" if k == monthly.DEFAULT_ENTRY else k): v
                                for k, v in e.items()} for t, e in old["sets"]["fixed"].items()}
    new = _run("2027-01", 0.90, 0.12)
    assert any("coverage fell" in f for f in monthly.regressions([old, new]))
    assert "| 2026-12 | fixed | standard | 98% | 0% |" in monthly.render([old, new])
