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
"""Geo experiment readout: the lift in treated regions against a counterfactual built from
the regions left alone.

Two counterfactual models are fitted, and each test uses the one with the smaller placebo
error on its own design and window (below).

Ridge toward TBR. The counterfactual for the treated regions' total is a ridge
regression on the control regions, each divided by its own pre-period average so a small region and a large one
enter on the same footing. The ridge does not shrink toward zero weights. It shrinks
toward time-based regression (TBR): every control region weighted equally, scaled by one
slope fitted on the pre-period. The penalty grows with the number of control regions per
pre-period, so a short pre-period with many regions falls back to TBR and a long one is
free to weight the regions that track the treated group best.

Synthetic control. Simplex weights on the control regions, each demeaned by its
pre-period average, matching the treated regions' average: the model Meta GeoLift runs
by default (augsynth with no outcome model and unit fixed effects).

Choice and range: groups of control regions the size of the treated group are read out
over the test window as if they had been treated (their true lift is zero). The spread of
those placebo lifts, for each model, is its error on this design. The test uses the model
with the smaller error, and that model's placebo lifts give the 90% range. With too few
control regions for that, windows of the test's length inside the pre-period are used
instead, with the ridge model.

Graded on placebo tests (true lift zero) against GeoLift, CausalImpact, Meridian GeoX and
difference in differences: see ``benchmarks/PLACEBO_BENCHMARK.md``.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import nnls

__all__ = ["GeoLiftTest", "GeoLiftResult", "counterfactual_total", "design_geo_test"]


def _tbr_shrunk_ridge(pre_t: np.ndarray, pre_c: np.ndarray, win_c: np.ndarray,
                      penalty: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Counterfactual per period for the treated total over the window, and the weights.

    pre_t: (T, n_treated) treated regions before the test; pre_c: (T, n_control);
    win_c: (L, n_control) control regions during the test.
    """
    y = pre_t.sum(1)
    T, n = pre_c.shape
    scale = pre_c.mean(0)
    scale = np.where(scale > 0, scale, 1.0)
    X, Q = pre_c / scale, win_c / scale
    xm = X.mean(1)
    vx = np.var(xm)
    slope = max(0.0, float(np.cov(xm, y, bias=True)[0, 1] / vx)) if vx > 1e-12 else 0.0
    b0 = np.full(n, slope / n)
    mu = X.mean(0)
    Xd = X - mu
    resid = (y - y.mean()) - Xd @ b0
    U, sv, Vt = np.linalg.svd(Xd, full_matrices=False)
    lam = (n / T) if penalty is None else penalty
    base = (sv ** 2).sum() / n if n else 1.0
    beta = b0 + Vt.T @ (sv / (sv ** 2 + lam * base + 1e-12) * (U.T @ resid))
    return (Q - mu) @ beta + y.mean(), beta / scale


def _synthetic_control(pre_t: np.ndarray, pre_c: np.ndarray, win_c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Demeaned synthetic control (GeoLift's default): simplex weights matching the treated mean."""
    y = pre_t.mean(1)
    xm = pre_c.mean(0)
    Xd, yd = pre_c - xm, y - y.mean()
    s = np.abs(yd).mean() + 1e-9
    n = pre_c.shape[1]
    A = np.vstack([Xd / s, 1e4 * np.ones((1, n))])
    w = nnls(A, np.r_[yd / s, 1e4], maxiter=50 * n)[0]
    return ((win_c - xm) @ w + y.mean()) * pre_t.shape[1], w * pre_t.shape[1]


MODELS = ("ridge_tbr", "synthetic_control")


def counterfactual_total(pre_t, pre_c, win_c, penalty: float | None = None, model: str = "ridge_tbr") -> float:
    """Counterfactual total of the treated regions over the test window (array inputs)."""
    a = [np.asarray(v, float) for v in (pre_t, pre_c, win_c)]
    if model == "ridge_tbr":
        cf, _ = _tbr_shrunk_ridge(*a, penalty)
    elif model == "synthetic_control":
        cf, _ = _synthetic_control(*a)
    else:
        raise ValueError(f"model must be one of {MODELS}")
    return float(cf.sum())


@dataclass
class GeoLiftResult:
    """What a geo test measured. ``lift`` is in percent of the counterfactual."""

    lift: float
    lift_low: float
    lift_high: float
    incremental: float
    incremental_se: float
    observed: float
    counterfactual: float
    n_treated: int
    n_control: int
    periods: int
    model: str
    placebo_error_by_model: dict
    placebo_errors: np.ndarray = field(repr=False)
    series: pd.DataFrame = field(repr=False)
    weights: pd.Series = field(repr=False)

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame({
            "lift_pct": [self.lift], "lift_pct_low": [self.lift_low], "lift_pct_high": [self.lift_high],
            "incremental": [self.incremental], "incremental_se": [self.incremental_se],
            "observed": [self.observed], "counterfactual": [self.counterfactual],
            "treated_regions": [self.n_treated], "control_regions": [self.n_control],
            "periods": [self.periods], "model": [self.model], "placebos": [len(self.placebo_errors)],
        })

    def as_lift_test(self, channel: str, start, end, spend_change: float | None = None,
                     factor: float | None = None, geos=None, treated_share: float | None = None,
                     data_has_test: bool = True) -> dict:
        """One row for ``papilon.MMM(lift_tests=[...])`` or ``papilon.GeoMMM(lift_tests=[...])``.

        For a national :class:`papilon.MMM`, give ``factor`` and ``treated_share``. ``factor`` is
        what the test regions ran: 0 for a full stop, 2 for doubled spend. ``treated_share`` is the
        test regions' share of the channel's spend before the test. The lift and its standard error
        are divided by that share, so the row says what the same change would have done everywhere.
        This assumes the test regions respond like the rest.

        National totals already include the spend the test changed. The row says so
        (``share_changed``), and the model measures the lift from the spend there would have been
        without the test. If the model is fitted only on regions the test left alone, pass
        ``data_has_test=False`` and make ``treated_share`` the test regions' spend divided by the
        spend of the regions modeled.

        For a :class:`papilon.GeoMMM`, pass the treated regions as ``geos``, with ``factor`` or the
        change in their spend as ``spend_change``. Nothing is scaled.

        Without ``treated_share`` or ``geos`` the row is returned unscaled, with a warning: a national
        model reads ``spend_change`` from a full stop in some regions as a small cut everywhere.
        """
        if spend_change is None and factor is None:
            raise ValueError("give factor with treated_share (national models), or geos with factor or spend_change")
        scale = 1.0
        if treated_share is not None:
            if geos is not None:
                raise ValueError("give treated_share (national models) or geos (GeoMMM), not both")
            if factor is None or spend_change is not None:
                raise ValueError("treated_share goes with factor, the multiple of usual spend the test regions ran, "
                                 "not with spend_change")
            if not 0 < treated_share <= (1 if data_has_test else 10):      # untouched regions can be the smaller group
                raise ValueError("treated_share is a positive fraction (0.2 for a fifth), not a percentage")
            scale = 1 / float(treated_share)
        elif geos is None:
            warnings.warn(
                "as_lift_test without treated_share or geos returns the lift of the test regions alone. A national "
                "model then reads the test as a different one: spend_change from a full stop in some regions looks "
                "like a small cut everywhere. For MMM give factor (0 for a full stop) and treated_share, the test "
                "regions' share of the channel's spend before the test. For GeoMMM give geos.",
                UserWarning, stacklevel=2)
        row = {"channel": channel, "start": str(start), "end": str(end),
               "lift": self.incremental * scale, "se": self.incremental_se * scale}
        if geos is not None:
            row["geos"] = list(geos)
        if spend_change is not None:
            row["spend_change"] = float(spend_change)
        else:
            row["factor"] = float(factor)
        if treated_share is not None and data_has_test:
            row["share_changed"] = float(treated_share)
        return row


def _fit_model(model, pt, pc, qc, penalty):
    if model == "ridge_tbr":
        return _tbr_shrunk_ridge(pt, pc, qc, penalty)
    return _synthetic_control(pt, pc, qc)


class GeoLiftTest:
    """Read out a geo experiment.

    Parameters
    ----------
    data : long DataFrame, one row per region and period.
    kpi : outcome column (sales, orders, sign-ups).
    date_col, geo_col : period and region columns.
    treated : regions that received the change.
    start, end : first and last period of the test (inclusive).
    exclude : regions to leave out of the control group (spillover, other tests).
    model : "auto" (default: the model with the smaller placebo error on this design),
        "ridge_tbr" or "synthetic_control".
    penalty : ridge penalty; default ``control regions / pre-period length``.
    placebos : placebo groups used to choose the model and size the range.

    Examples
    --------
    >>> test = GeoLiftTest(df, "sales", "date", "region", treated=["denver", "omaha"],
    ...                    start="2026-03-02", end="2026-03-29").fit()
    >>> test.result.summary()
    """

    def __init__(self, data: pd.DataFrame, kpi: str, date_col: str, geo_col: str, treated,
                 start, end, exclude=None, penalty: float | None = None, backtests: int = 12,
                 placebos: int = 50, seed: int = 0, model: str = "auto"):
        if model not in ("auto",) + MODELS:
            raise ValueError(f"model must be 'auto' or one of {MODELS}")
        self.kpi, self.date_col, self.geo_col = kpi, date_col, geo_col
        wide = data.pivot_table(index=date_col, columns=geo_col, values=kpi, aggfunc="sum").sort_index()
        wide.index = pd.to_datetime(wide.index)
        treated = list(treated)
        missing = [g for g in treated if g not in wide.columns]
        if missing:
            raise ValueError(f"treated regions not in the data: {missing}")
        drop = set(exclude or [])
        controls = [g for g in wide.columns if g not in treated and g not in drop]
        gaps = wide[treated + controls].isna().any()
        if gaps.any():
            raise ValueError(f"regions with missing periods: {list(gaps[gaps].index)[:10]}; fill or exclude them")
        if len(controls) < 2:
            raise ValueError("need at least two control regions")
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        pre = wide.index < start
        win = (wide.index >= start) & (wide.index <= end)
        if not win.any():
            raise ValueError("no periods between start and end")
        L = int(win.sum())
        if pre.sum() < 2 * L + 2:
            raise ValueError(f"the pre-period has {int(pre.sum())} periods; need at least {2 * L + 2} for a test of {L}")
        self.wide, self.treated, self.controls = wide, treated, controls
        self.pre, self.win, self.L = pre, win, L
        self.penalty, self.n_backtests = penalty, int(backtests)
        self.n_placebos, self.seed, self.model = int(placebos), seed, model
        self.result: GeoLiftResult | None = None

    def _arrays(self):
        W = self.wide
        return (W.loc[self.pre, self.treated].to_numpy(float), W.loc[self.pre, self.controls].to_numpy(float),
                W.loc[self.win, self.treated].to_numpy(float), W.loc[self.win, self.controls].to_numpy(float))

    def _models(self):
        return MODELS if self.model == "auto" else (self.model,)

    def _backtests(self, pt, pc, model="ridge_tbr"):
        L, step, errs = self.L, max(1, self.L // 2), []
        for j in range(self.n_backtests):
            e = pt.shape[0] - j * step
            if e - L < max(2 * L, 10):
                break
            cf = counterfactual_total(pt[:e - L], pc[:e - L], pc[e - L:e], self.penalty, model)
            errs.append(100 * (pt[e - L:e].sum() - cf) / abs(cf))
        return np.array(errs)

    def _space_placebos(self, pc, qc, k, rng, models=None):
        """Placebo lifts per model: groups of k control regions read out over the window."""
        models = models or self._models()
        G = pc.shape[1]
        k = min(k, G - 2)
        out = {m: [] for m in models}
        if k < 1 or G - k < 2:
            return {m: np.array([]) for m in models}
        for _ in range(self.n_placebos):
            mask = np.zeros(G, bool)
            mask[rng.choice(G, k, replace=False)] = True
            act = qc[:, mask].sum()
            for m in models:
                cf = counterfactual_total(pc[:, mask], pc[:, ~mask], qc[:, ~mask], self.penalty, m)
                out[m].append(100 * (act - cf) / abs(cf))
        return {m: np.array(v) for m, v in out.items()}

    @staticmethod
    def _half_width(errs):
        if len(errs) < 3:
            return float("nan"), float("nan")
        rmse = float(np.sqrt(np.mean(errs ** 2)) * np.sqrt(1 + 1 / len(errs)))
        return rmse, float(stats.t.ppf(0.95, len(errs) - 1)) * rmse

    def _readout(self, pt, pc, qt, qc, rng):
        errs = self._space_placebos(pc, qc, qt.shape[1], rng)
        if min(len(v) for v in errs.values()) < 10:
            model = "ridge_tbr" if self.model == "auto" else self.model
            errs = {model: self._backtests(pt, pc, model)}
        scores = {m: float(np.sqrt(np.mean(v ** 2))) if len(v) else float("inf") for m, v in errs.items()}
        model = min(scores, key=scores.get)
        cf_t, w = _fit_model(model, pt, pc, qc, self.penalty)
        cf = float(cf_t.sum())
        lift = 100 * (float(qt.sum()) - cf) / abs(cf)
        rmse, half = self._half_width(errs[model])
        return lift, half, rmse, model, scores, errs[model], cf_t, w

    def fit(self) -> "GeoLiftTest":
        pt, pc, qt, qc = self._arrays()
        lift, half, rmse, model, scores, errs, cf_t, w = self._readout(pt, pc, qt, qc, np.random.default_rng(self.seed))
        obs, cf = float(qt.sum()), float(cf_t.sum())
        series = pd.DataFrame({"observed": self.wide.loc[self.win, self.treated].sum(axis=1).to_numpy(),
                               "counterfactual": cf_t}, index=self.wide.index[self.win])
        self.result = GeoLiftResult(
            lift=lift, lift_low=lift - half, lift_high=lift + half,
            incremental=obs - cf, incremental_se=abs(cf) * rmse / 100,
            observed=obs, counterfactual=cf, n_treated=len(self.treated), n_control=len(self.controls),
            periods=self.L, model=model, placebo_error_by_model=scores, placebo_errors=errs, series=series,
            weights=pd.Series(w, index=self.controls, name="weight"))
        return self

    def placebo_error(self, n: int = 200, share: float | None = None, seed: int = 0) -> dict:
        """Placebo error for this design on this data, before or after the test.

        Picks ``n`` random groups of control regions (the treated group's size, or ``share``
        of the controls), pretends each was treated over the last ``L`` pre-period periods
        and reads it out exactly as ``fit`` would, model choice included. The truth is zero.
        Returns the root mean squared lift in percentage points (the placebo error), its bias
        and how often the 90% range held zero.
        """
        rng = np.random.default_rng(seed)
        P = self.wide.loc[self.pre, self.controls].to_numpy(float)
        T, G = P.shape
        k = max(2, int(round(share * G))) if share else min(len(self.treated), G - 3)
        est, held = [], []
        for _ in range(n):
            m = np.zeros(G, bool)
            m[rng.choice(G, k, replace=False)] = True
            lift, half, *_ = self._readout(P[:T - self.L, m], P[:T - self.L, ~m], P[T - self.L:, m], P[T - self.L:, ~m], rng)
            est.append(lift)
            held.append(abs(lift) <= half)
        est = np.array(est)
        return {"placebo_error": float(np.sqrt(np.mean(est ** 2))), "bias": float(est.mean()),
                "range_holds_zero": float(np.mean(held)), "placebos": n, "group_size": k}


def design_geo_test(data: pd.DataFrame, kpi: str, date_col: str, geo_col: str, periods: int, shares=(0.1, 0.2, 0.3, 0.5),
                    exclude=None, never_treat=None, tries: int = 40, power: float = 0.8, seed: int = 0,
                    model: str = "ridge_tbr") -> pd.DataFrame:
    """Choose which regions to test in, and see how small a lift the test could detect.

    For each share of the outcome in ``shares``, tries random groups of regions of about that
    size, reads each out on past windows where nothing happened, and keeps the group with the
    smallest error. Groups are picked on half of the past windows and scored on the other
    half, so the error reported is not flattered by the search; it is then averaged with the error
    of a typical group, since a few windows say little about any one group.

    ``periods`` is the length of the test. ``never_treat`` regions stay in the control group; ``exclude``
    drops regions altogether. ``detectable_lift_pct`` is the lift, in percent of the test regions'
    outcome, that a 90% range would separate from zero with probability ``power``; ``detectable_total`` is the
    same in units of the outcome. ``typical_error_pct`` is the error of a random group, for comparison.
    ``attrs["groups"]`` maps each share to its control regions.
    """
    wide = data.pivot_table(index=date_col, columns=geo_col, values=kpi, aggfunc="sum").sort_index().drop(columns=list(exclude or []))
    if wide.isna().any().any():
        raise ValueError("every region needs every period; fill or exclude the incomplete ones")
    W, names, L = wide.to_numpy(float), list(wide.columns), int(periods)
    T, G = W.shape
    windows = [e for e in range(T, 0, -max(1, L)) if e - L >= max(2 * L, 10)][:12]
    if len(windows) < 4:
        raise ValueError(f"{T} periods of history is too short to plan a test of {L}; about {max(2 * L, 10) + 4 * L} are needed")
    size, rng = W.sum(axis=0) / W.sum(), np.random.default_rng(seed)
    can = [i for i, g in enumerate(names) if g not in set(never_treat or [])]

    def errors(m, ends):
        out = []
        for e in ends:
            cf = counterfactual_total(W[:e - L][:, m], W[:e - L][:, ~m], W[e - L:e][:, ~m], None, model)
            out.append(100 * (W[e - L:e][:, m].sum() - cf) / abs(cf))
        return np.array(out)
    rmse = lambda v: float(np.sqrt(np.mean(v ** 2)))
    rows, groups = [], {}
    for share in shares:
        found = {}
        for _ in range(4 * tries):
            m, order = np.zeros(G, bool), rng.permutation(can)
            for i in order:
                if size[m].sum() + size[i] <= 1.15 * share and size[m].sum() < 0.9 * share:
                    m[i] = True
            if m.any() and G - m.sum() >= 2 and abs(size[m].sum() / share - 1) <= 0.35:
                found[m.tobytes()] = m
            if len(found) >= tries:
                break
        if not found:
            continue
        pick, score = windows[::2], windows[1::2]
        tried = [(rmse(errors(m, pick)), m) for m in found.values()]
        best = min(tried, key=lambda t: t[0])[1]
        held = errors(best, score)
        typical, n = float(np.median([rmse(errors(m, score)) for _, m in tried])), len(held)
        # a handful of past windows says little about one group, so its error is averaged with the typical one
        err, df = float(np.sqrt((n * rmse(held) ** 2 + 6 * typical ** 2) / (n + 6))), n + 5
        lift = err * float(stats.t.ppf(0.95, df) + stats.t.ppf(power, df))
        outcome = float(W[-L:][:, best].sum())
        chosen = [names[i] for i in np.where(best)[0]]
        groups[share] = [n for n in names if n not in chosen]
        rows.append({"share": share, "regions": chosen, "actual_share": float(size[best].sum()), "error_pct": err,
                     "typical_error_pct": typical, "detectable_lift_pct": lift,
                     "detectable_total": lift / 100 * outcome, "outcome_in_test": outcome})
    if not rows:
        raise ValueError("no group of regions matches those shares; try larger shares")
    out = pd.DataFrame(rows)
    out.attrs["groups"] = groups
    return out
