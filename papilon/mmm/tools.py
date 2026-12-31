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
"""Checks and planning tools shared by :class:`papilon.MMM` and :class:`papilon.GeoMMM`.

Model review, fit statistics, prior against posterior, sensitivity to the prior,
rolling cross-validation, baseline choice, returns over time, cost per outcome,
budgets that hit a target return, and flighting comparisons.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize

__all__ = ["ModelTools"]


class ModelTools:
    """Methods added to the mix models. Not meant to be used on its own."""

    # ------------------------------------------------------------------ setup
    @classmethod
    def from_config(cls, config, data: pd.DataFrame):
        """Build an unfitted model from a dict, a JSON file or a YAML file of constructor arguments."""
        if not isinstance(config, dict):
            text = Path(config).read_text()
            if str(config).endswith((".yml", ".yaml")):
                try:
                    import yaml
                except ImportError as e:
                    raise ImportError("pip install pyyaml to read a YAML config") from e
                config = yaml.safe_load(text)
            else:
                config = json.loads(text)
        kw = dict(config)
        for key in ("roi_priors", "reach_frequency", "saturation_prior"):
            if kw.get(key):
                kw[key] = {c: tuple(v) for c, v in kw[key].items()}
        if isinstance(kw.get("alpha_prior"), list):
            kw["alpha_prior"] = tuple(kw["alpha_prior"])
        return cls(data, **kw)

    # ------------------------------------------------------------------ prior
    def _prior_z(self, fam, n, rng):
        """Unconstrained parameters drawn from the prior."""
        from . import model as m
        logit = lambda p: np.log(p) - np.log1p(-p)
        cols = []
        for c, names in zip(self.channels, self._layout(fam)):
            for nm in names:
                g = rng.standard_normal(n)
                if nm == "za":
                    z = logit(np.clip(rng.beta(*self.alpha_prior[c], n), 1e-9, 1 - 1e-9))
                elif nm == "zu":
                    z = logit(np.clip(rng.beta(2, 2, n), 1e-9, 1 - 1e-9))
                elif nm == "zb":
                    z = np.log(np.maximum(np.abs(g) * self._b_prior(c, fam), 1e-12))
                else:
                    mu, sd = {"zwk": (m._WK_MU, m._WK_SD), "zwl": (m._WL_MU, m._WL_SD), "zh": self._hs_prior[c],
                              "zs": (m._SHAPE_MU, m._SHAPE_SD), "zg": (0, m._TV_SD), "zc": (0, m._CP_SD),
                              "zrk": (np.log(self._rf_stats[c][1]) if c in self._rf_stats else 0, 0.5),
                              "zrs": (m._RFS_MU, m._RFS_SD), "zt": (np.log(0.3), 0.5)}[nm]
                    z = mu + sd * g
                cols.append(z)
        return np.stack(cols, axis=1)

    def prior_roas(self, n: int = 2000, seed: int | None = None) -> np.ndarray:
        """Return on spend implied by the priors before any data, shape (draws, paid channels).

        Lift tests and return priors are not included: this is the model's own starting point.
        """
        rng = np.random.default_rng(self.seed + 41 if seed is None else seed)
        P, _ = self._unpack_batch(self._prior_z(self._fam, n, rng), self._fam)
        return self._roas_from(P, rng)

    def _roas_from(self, P, rng):
        eff = self._effects(P)[:, :, :len(self.media)]
        return self._contrib(eff).sum(axis=0) / self._spend_tot

    def prior_posterior(self, n: int = 2000) -> pd.DataFrame:
        """Each channel's return before and after the data, and how much the data narrowed it.

        ``learned`` is one minus the ratio of the posterior's 90% width to the prior's.
        Near zero, the reported return is mostly the prior: run a lift test before
        moving money on it.
        """
        self._require_fit()
        q = lambda v: np.quantile(v, [0.05, 0.5, 0.95], axis=0)
        a, b = q(self.prior_roas(n)), q(self.roas_draws()["roas"])
        return pd.DataFrame({"prior_p05": a[0], "prior_median": a[1], "prior_p95": a[2],
                             "posterior_p05": b[0], "posterior_median": b[1], "posterior_p95": b[2],
                             "learned": 1 - (b[2] - b[0]) / np.maximum(a[2] - a[0], 1e-12)},
                            index=pd.Index(self.media, name="channel"))

    def prior_sensitivity(self, factor: float = 1.5) -> pd.DataFrame:
        """How far each channel's return moves if its prior on returns were tighter or wider.

        Reweights the posterior draws as if the channel's prior scale had been divided
        and multiplied by ``factor``, so nothing is refitted. ``sensitive`` marks channels
        whose mean return moves by more than a quarter of their 90% range. ``ess`` is the
        effective share of draws left; below about 0.1, refit with the other prior instead.
        """
        self._require_fit()
        roas, rows = self.roas_draws()["roas"], []
        for j, c in enumerate(self.media):
            s, b = self._b_prior(c, self._fam), self._draws["beta"][:, j]
            width = np.quantile(roas[:, j], 0.95) - np.quantile(roas[:, j], 0.05)
            row = {"channel": c, "roas_mean": roas[:, j].mean()}
            for name, k in (("tighter", 1 / factor), ("wider", factor)):
                lw = -0.5 * (b / (k * s)) ** 2 + 0.5 * (b / s) ** 2
                w = np.exp(lw - lw.max()); w /= w.sum()
                row[f"roas_{name}"] = float(w @ roas[:, j])
                row["ess"] = min(row.get("ess", 1.0), float(1 / (w ** 2).sum() / len(w)))
            moved = max(abs(row["roas_tighter"] - row["roas_mean"]), abs(row["roas_wider"] - row["roas_mean"]))
            row["sensitive"] = bool(moved > 0.25 * width)
            rows.append(row)
        return pd.DataFrame(rows).set_index("channel")

    # -------------------------------------------------------------------- fit
    def _fitted(self):
        """Actual and fitted target per period, summed over regions."""
        d = self.decompose()
        return d["actual"].to_numpy(), d["fitted"].to_numpy(), d["baseline"].to_numpy()

    def fit_metrics(self) -> pd.Series:
        """In-sample fit: R squared, MAPE, spend-weighted MAPE and leftover pattern in the residuals.

        A good fit does not show that channel returns are right. ``residual_autocorrelation``
        above about 0.3 means the baseline is missing something that moves slowly;
        see :meth:`compare_baselines` and ``noise="ar1"``. With ``noise="ar1"`` it is what is
        left after the carryover the model allows for.
        """
        self._require_fit()
        y, f, _ = self._fitted()
        e = y - f
        w = self._white(np.log(y / f) if self._rho and self._log else e)
        return pd.Series({"r_squared": 1 - e.var() / y.var(), "mape": np.mean(np.abs(e / y)),
                          "wmape": np.abs(e).sum() / np.abs(y).sum(),
                          "residual_autocorrelation": np.corrcoef(w[1:], w[:-1])[0, 1], "periods": len(y)})

    def review(self) -> pd.DataFrame:
        """A health check of the fitted model: one row per check, with pass, look or fail.

        Covers sampling, fit, leftover pattern, a baseline that goes negative, channels
        whose spend moves together, returns that are mostly prior, very wide ranges and
        channels the plan cannot rank. It takes seconds and refits nothing.
        :meth:`backtest`, :meth:`self_check` and a lift test answer deeper questions.
        """
        self._require_fit()
        rows = []
        add = lambda check, status, detail: rows.append({"check": check, "status": status, "detail": detail})
        bad = [k for k, g in self.gate_results.items() if not g.passed]
        add("sampling", "fail" if bad else "pass",
            f"the sampler did not converge for {bad}" if bad else "posterior draws passed the inference gate")
        m = self.fit_metrics()
        add("fit", "pass" if m.r_squared > 0.6 else "look", f"R squared {m.r_squared:.2f}, MAPE {m.mape:.1%}")
        ac = m.residual_autocorrelation
        add("residual pattern", "pass" if abs(ac) < 0.3 else "look",
            f"residual autocorrelation {ac:.2f}" + ("" if abs(ac) < 0.3 else "; try noise=\"ar1\" or a more flexible baseline"))
        base = self._fitted()[2]
        neg = float(np.mean(base < 0))
        add("baseline", "pass" if neg == 0 else "look" if neg < 0.1 else "fail",
            "never negative" if neg == 0 else f"negative in {neg:.0%} of periods, so media is given too much credit")
        X = np.asarray(self.spend_raw, dtype=float)
        live = [j for j in range(X.shape[1]) if X[:, j].std() > 0]
        if len(live) > 1:
            Z = (X[:, live] - X[:, live].mean(0)) / X[:, live].std(0)
            vif = np.diag(np.linalg.pinv(np.corrcoef(Z.T)))
            high = [f"{self.media[j]} ({v:.0f})" for j, v in zip(live, vif) if v > 10]
            add("overlapping spend", "look" if high else "pass",
                "variance inflation above 10: " + ", ".join(high) if high else "no channel is nearly a mix of the others")
        pp = self.prior_posterior(1000)
        weak = [c for c in pp.index if pp.learned[c] < 0.2]
        add("learning", "look" if weak else "pass",
            "returns still close to the prior: " + ", ".join(weak) if weak else "the data narrowed every channel's return")
        roi = self.get_roi()
        wide = [c for c in roi.index if roi.roas_p95[c] - roi.roas_p05[c] > 2 * roi.roas_mean[c]]
        add("width of ranges", "look" if wide else "pass",
            "90% range wider than twice the estimate: " + ", ".join(wide) if wide else "every range is narrower than twice its estimate")
        pairs = self.indistinguishable_channels()
        add("ranking", "look" if len(pairs) else "pass",
            "cannot rank " + "; ".join(f"{a} and {b}" for a, b in pairs[["channel_a", "channel_b"]].to_numpy())
            if len(pairs) else "marginal returns can be ranked for every pair")
        return pd.DataFrame(rows).set_index("check")

    def cross_validate(self, folds: int = 4, horizon: int = 8, n_starts: int = 1) -> pd.DataFrame:
        """Refit on growing windows and forecast the ``horizon`` periods after each.

        One row per fold with the error, how often the 90% range held the actual, a
        proper score for the whole forecast (CRPS, in target units) and each channel's
        return on that window. ``attrs["summary"]`` averages them and reports how much
        returns moved between folds, which a single holdout cannot show.
        """
        self._require_fit()
        dates = self._dates_fit
        n = len(dates)
        need = max(52, 2 * self._base_x.shape[1] if hasattr(self, "_base_x") else 52)
        if n - folds * horizon < need:
            raise ValueError(f"{folds} folds of {horizon} periods leave fewer than {need} periods to fit the first")
        rows = []
        when = pd.to_datetime(self.data[self.date_col])
        for k in range(folds, 0, -1):
            cut, stop = dates[n - k * horizon], dates[n - (k - 1) * horizon - 1]
            train = self.data[when < cut].reset_index(drop=True)
            test = self.data[(when >= cut) & (when <= stop)].reset_index(drop=True)
            m = self._clone(train).fit(n_starts=n_starts)
            draws, actual = m._total_forecast(test)
            lo, hi = np.quantile(draws, [0.05, 0.95], axis=1)
            s = np.sort(draws, axis=1); L = s.shape[1]
            crps = np.abs(draws - actual[:, None]).mean(1) - (s @ (2 * np.arange(1, L + 1) - L - 1)) / L ** 2
            rows.append({"train_until": train[self.date_col].max(), "periods": horizon,
                         "mape": float(np.mean(np.abs(draws.mean(1) - actual) / np.abs(actual))),
                         "coverage_90": float(np.mean((actual >= lo) & (actual <= hi))), "crps": float(crps.mean()),
                         **{f"roas_{c}": v for c, v in m.get_roi().roas_mean.items()}})
        out = pd.DataFrame(rows)
        r = out[[f"roas_{c}" for c in self.media]]
        out.attrs["summary"] = {"mape": float(out.mape.mean()), "coverage_90": float(out.coverage_90.mean()),
                                "crps": float(out.crps.mean()),
                                "roas_spread": {c: float(np.ptp(r[f"roas_{c}"])) for c in self.media}}
        return out

    def _total_forecast(self, test):
        return self._predict(test, seed=self.seed + 1)["draws"], test[self.target].to_numpy(dtype=float)

    def compare_baselines(self, drift=(0, 2, 4, 6), n_starts: int = 1) -> pd.DataFrame:
        """Fit baselines of growing flexibility and compare them by marginal likelihood.

        ``drift`` lists values of ``baseline_drift``: the number of slow waves the baseline
        may follow beyond trend and season. The marginal likelihood charges for each one,
        so extra flexibility wins only when the data pay for it. The table is sorted with
        the best first, and ``attrs["best"]`` is that model, already fitted.
        """
        fits = {k: self._clone(self.data, baseline_drift=int(k)).fit(n_starts=n_starts) for k in drift}
        ev = {k: next(iter(m.gate_results.values())).log_evidence for k, m in fits.items()}
        top = max(ev.values())
        p = np.exp(np.array(list(ev.values())) - top); p /= p.sum()
        out = pd.DataFrame({"log_evidence": list(ev.values()), "probability": p,
                            **{f"roas_{c}": [m.get_roi().roas_mean[c] for m in fits.values()] for c in self.media}},
                           index=pd.Index(list(ev), name="baseline_drift")).sort_values("log_evidence", ascending=False)
        out.attrs["best"] = fits[out.index[0]]
        return out

    # ---------------------------------------------------------------- returns
    def _period_contrib(self):
        """Contribution draws per period and paid channel, and spend, both summed over regions."""
        eff = self._effects(self._draws)[:, :, :len(self.media)]
        return self._contrib(eff), self.spend_raw

    def roi_over_time(self, freq: str = "QS") -> pd.DataFrame:
        """Return on spend per channel in each quarter, or any pandas period code, with a 90% range.

        Contribution is counted in the period it arrives, so a quarter that follows a
        burst of spend looks better than its own spend earned.
        """
        self._require_fit()
        c, x = self._period_contrib()
        rows = []
        for start, idx in pd.Series(np.arange(len(self._dates_fit)), index=self._dates_fit).resample(freq):
            i = idx.to_numpy()
            if not len(i):
                continue
            s = x[i].sum(axis=0)
            for j, ch in enumerate(self.media):
                if s[j] > 0:
                    v = c[i, :, j].sum(axis=0) / s[j]
                    rows.append({"period": start, "channel": ch, "spend": s[j], "roas_mean": v.mean(),
                                 "roas_p05": np.quantile(v, 0.05), "roas_p95": np.quantile(v, 0.95)})
        return pd.DataFrame(rows)

    def get_cost_per_outcome(self) -> pd.DataFrame:
        """Spend per extra unit of the target (cost per order, sign-up or install), average and marginal.

        Use it when the target is a count, not revenue. Medians and 90% ranges, because
        a cost has no finite mean when the return might be near zero.
        """
        self._require_fit()
        r = self.roas_draws()
        with np.errstate(divide="ignore"):
            a, m = 1 / r["roas"], 1 / r["mroas"]
        q = lambda v, p: np.quantile(v, p, axis=0)
        return pd.DataFrame({"spend": self._spend_tot, "cost_median": q(a, 0.5), "cost_p05": q(a, 0.05),
                             "cost_p95": q(a, 0.95), "marginal_cost_median": q(m, 0.5)},
                            index=pd.Index(self.media, name="channel"))

    # --------------------------------------------------------------- planning
    def optimize_to_target(self, target_roi: float | None = None, target_marginal_roi: float | None = None,
                           bounds: dict | None = None, max_change: float | None = 0.5, groups=None,
                           prices=None, price_growth=None) -> pd.DataFrame:
        """Set the size of the budget as well as its mix, from a return you need to earn.

        ``target_marginal_roi`` spends on each channel until the last dollar returns this
        much. ``target_roi`` finds the budget with the most contribution whose average
        return is at least this. Give one of them. Limits work as in
        :meth:`optimize_budget`, with ``max_change`` around each channel's historical
        spend. ``attrs["summary"]`` has the total, the return and the chance of meeting
        the target; ``limited`` marks channels stopped by a limit and not by the target.
        """
        self._require_fit()
        if (target_roi is None) == (target_marginal_roi is None):
            raise ValueError("give target_roi or target_marginal_roi, not both")
        hist = self.spend_raw.mean(axis=0)
        lims = []
        for j, c in enumerate(self.media):
            lo, hi = (bounds or {}).get(c, (0.0, 3.0 * hist[j]))
            if max_change is not None:
                lo, hi = max(lo, hist[j] * (1 - max_change)), min(hi, hist[j] * (1 + max_change))
            lims.append((lo, max(hi, lo)))
        units = self._units(prices, price_growth)
        value = lambda x: float(self._steady(units(x)).mean())
        cons = self._group_rows(groups)
        size = max(hist.sum(), 1e-9)
        if target_roi is not None:
            f = lambda x: -value(x) / size
            cons = cons + [{"type": "ineq", "fun": lambda x: (value(x) - target_roi * x.sum()) / size}]
        else:
            f = lambda x: -(value(x) - target_marginal_roi * x.sum()) / size
        lo, hi = np.array(lims).T
        best = None
        for t in (0.0, 0.5, 1.0):
            r = optimize.minimize(f, lo + t * (hi - lo), method="SLSQP", bounds=lims, constraints=cons,
                                  options={"maxiter": 500, "ftol": 1e-11})
            if all(c["fun"](r.x) > -1e-5 for c in cons) and (best is None or r.fun < best.fun):
                best = r
        if best is None:
            raise ValueError("no budget inside these limits reaches the target")
        x = best.x
        v = self._steady(units(x))
        out = pd.DataFrame({"historical_spend": hist, "planned_spend": x, "contribution": self._by_channel(units(x)),
                            "limited": (x < lo + 1e-3 * np.maximum(hist, 1e-9)) | (x > hi - 1e-3 * np.maximum(hist, 1e-9))},
                           index=pd.Index(self.media, name="channel"))
        roi = v / max(x.sum(), 1e-12)
        out.attrs["summary"] = {"total_spend": float(x.sum()), "contribution": float(v.mean()), "roi": float(roi.mean()),
                                "roi_p05": float(np.quantile(roi, 0.05)), "roi_p95": float(np.quantile(roi, 0.95)),
                                "prob_meets_target": float(np.mean(roi >= target_roi)) if target_roi is not None else None}
        return out

    def compare_flighting(self, channel: str, spend: float, periods: int = 26,
                          patterns: dict[str, list] | None = None) -> pd.DataFrame:
        """The same total spend on one channel, run in different patterns.

        ``spend`` is the average per period. The default patterns are always on, two on
        two off, four on four off, and front loaded; ``patterns`` maps a name to weights
        per period, which repeat to fill the horizon. Carryover past the horizon counts.
        Over a long horizon even spend wins under a concave curve; under an S-curve, bursts can.
        """
        self._require_fit()
        j = self.media.index(channel)
        if channel in self.reach_frequency:
            raise NotImplementedError("flighting of reach and frequency channels: use forecast() with your own plan")
        pats = patterns or {"always_on": [1], "2_on_2_off": [1, 1, 0, 0], "4_on_4_off": [1] * 4 + [0] * 4,
                            "front_loaded": list(np.linspace(1.6, 0.4, periods))}
        draws = {}
        for name, w in pats.items():
            w = np.resize(np.asarray(w, dtype=float), periods)
            x = np.concatenate([w / w.sum() * spend * periods, np.zeros(self.l_max)])
            draws[name] = self._flight_value(j, x)
        first = next(iter(draws.values()))
        return pd.DataFrame([{"pattern": k, "contribution_mean": v.mean(), "contribution_p05": np.quantile(v, 0.05),
                              "contribution_p95": np.quantile(v, 0.95), "prob_beats_first":
                              np.nan if v is first else float(np.mean(v > first))} for k, v in draws.items()]).set_index("pattern")

    def _flight_value(self, j, x):
        """Contribution draws of paid channel j from spend path x at the current effect level."""
        c, P, fam = self.media[j], self._draws, self._fam
        lag = self._lagged(x / self.spend_scale[j])
        kern = self._kernel(P, j, fam.carry[c])
        if c in self._sat_first:
            sat = sum(kern[:, l] * self._saturate(np.repeat(lag[:, l:l + 1], len(kern), 1), P, j, fam.sat[c])
                      for l in range(self.l_max))
        else:
            sat = self._saturate(lag @ kern.T, P, j, fam.sat[c])
        eff = P["beta"][:, j] * self._mult_now(P, j) * sat
        if self._log:
            o = self._curve(self.spend_raw.mean(axis=0) / self.spend_scale)
            return (self._level() * np.exp(o.sum(1) - o[:, j]) * np.expm1(eff)).sum(axis=0)
        return eff.sum(axis=0) * self.y_scale
