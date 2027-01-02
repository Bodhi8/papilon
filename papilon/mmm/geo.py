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
"""Geo-level marketing mix model with partial pooling across regions.

Regional data multiplies the evidence: each region's spend moves somewhat
independently, which separates channels that move together nationally. The model:

    sales[g, t] = baseline_g(t) + controls + sum_c beta[g, c] * f_c(adstock(spend[g, c])) + noise_g

Curve shapes (carryover, saturation) are shared by all regions, in each region's own
spend units (spend divided by that region's average), so a small region and a large
one saturate at the same share of their usual spend. Each region has its own effect
size beta[g, c], drawn around a pooled effect mu_c with spread tau_c: regions with
little information borrow from the rest, regions with a lot keep their own estimate.

Given the curve shapes, the model is linear in the baselines and the regional effects,
so those are integrated out exactly (a conjugate normal and inverse-gamma prior per
region, with the pooling prior on the effects). Sampling runs only over the shared
shapes, mu and tau: four or five parameters a channel whatever the number of regions,
which is what keeps Papilon's importance sampler accurate on dozens of regions.

Lift tests and return priors are linear in the regional effects too, so each one is
scored against its predictive distribution given the sales data, and the regional
effects are then conditioned on it. A test run in three regions moves those three
directly and the rest through the pooled effect.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import gammaln

from .model import _HALF_LOG_2PI, MMM, Family, GateResult  # noqa: F401  (GateResult re-exported for persistence)

__all__ = ["GeoMMM"]


def _common_factor(R: np.ndarray) -> np.ndarray:
    """Loadings of one common factor on a correlation matrix (iterated principal axis). Each share
    of variance is kept at or below 0.95, so no region's noise is taken to be wholly shared."""
    R = np.nan_to_num(R, nan=0.0)
    np.fill_diagonal(R, 1.0)
    G = len(R)
    share = np.full(G, max(float((R.sum() - G) / (G * (G - 1))), 0.0))
    load = np.sqrt(share)
    for _ in range(200):
        H = R.copy()
        np.fill_diagonal(H, share)
        vals, vecs = np.linalg.eigh(H)
        load = vecs[:, -1] * np.sqrt(max(vals[-1], 0.0))
        new = np.minimum(load ** 2, 0.95)
        done, share = np.max(np.abs(new - share)) < 1e-6, new
        if done:
            break
    load = np.sign(load) * np.sqrt(share)
    return load if load.sum() >= 0 else -load


class GeoMMM(MMM):
    """Marketing mix model across regions with partial pooling.

    Parameters
    ----------
    data : long DataFrame, one row per region and period.
    target, media, date_col, controls : as :class:`papilon.MMM`.
    geo_col : column naming the region (state, DMA, market).
    carryover, saturation, delayed, s_curve, time_varying, changepoints, saturation_prior,
    saturate_first : model form, shared by all regions.
    yearly_seasonality, trend, baseline_drift, events, l_max, period : baseline settings,
        applied per region (each region gets its own baseline and event effects).
    organic, reach_frequency : as :class:`papilon.MMM`, measured per region.
    lift_tests : as :class:`papilon.MMM`, plus an optional ``geos`` list of the regions
        that were treated (default: all). ``lift`` and ``spend_change`` are totals over them.
    roi_priors : prior return on spend over all regions, (mean, sd) by channel.
    roas_prior_scale : prior scale for the pooled return on spend (default 2.0).
    escalate : "smc" (default) or "none", as :class:`papilon.MMM`.
    shared_shocks : let surprises hit several regions in the same period (weather, news, the
        economy). Off by default, which treats every region's noise as its own and makes
        ranges too narrow when it is not. See :attr:`shared_noise` for what was found.
    """

    def __init__(self, data: pd.DataFrame, target: str, media: list[str], date_col: str, geo_col: str,
                 controls: list[str] | None = None, yearly_seasonality: int = 2, trend: bool = True,
                 l_max: int = 8, period: float = 52.18, seed: int = 0,
                 carryover: dict | None = None, saturation: dict | None = None,
                 delayed: list[str] | None = None, s_curve: list[str] | None = None,
                 alpha_prior=(2.0, 2.0), roas_prior_scale: float = 2.0, escalate: str = "smc",
                 organic: list[str] | None = None, reach_frequency: dict | None = None, lift_tests=None,
                 roi_priors: dict | None = None, time_varying: list[str] | None = None, tv_basis: int = 2,
                 changepoints: dict | None = None, baseline_drift: int = 0, events: dict | None = None,
                 saturation_prior: dict | None = None, saturate_first: list[str] | None = None,
                 link: str = "identity", shared_shocks: bool = False):
        if link != "identity":
            raise ValueError('regional models support link="identity" only')
        if escalate not in ("smc", "none"):
            raise ValueError('escalate must be "smc" or "none"')
        from .model import _event_spec
        self._config = dict(target=target, media=list(media), date_col=date_col, geo_col=geo_col,
                            controls=list(controls or []), yearly_seasonality=yearly_seasonality, trend=trend,
                            l_max=l_max, period=period, alpha_prior=alpha_prior,
                            roas_prior_scale=roas_prior_scale, escalate=escalate, organic=list(organic or []),
                            reach_frequency=dict(reach_frequency or {}), roi_priors=dict(roi_priors or {}),
                            tv_basis=tv_basis, baseline_drift=baseline_drift, events=_event_spec(events),
                            saturation_prior={c: list(v) for c, v in (saturation_prior or {}).items()},
                            saturate_first=list(saturate_first or []), shared_shocks=bool(shared_shocks),
                            lift_tests=None if lift_tests is None else pd.DataFrame(lift_tests).to_dict("records"))
        self._log, self._y_shift = False, 0.0
        self.target, self.media, self.date_col, self.geo_col = target, list(media), date_col, geo_col
        self.organic, self.controls = list(organic or []), list(controls or [])
        self.channels = self.media + self.organic
        self.l_max, self.period, self.seed, self.escalate = int(l_max), float(period), seed, escalate
        self.rng = np.random.default_rng(seed)
        self.n_tv, self.reach_frequency, self.roi_priors = int(tv_basis), dict(reach_frequency or {}), dict(roi_priors or {})
        for what, names in (("reach_frequency", self.reach_frequency), ("roi_priors", self.roi_priors)):
            unknown = set(names) - set(self.media)
            if unknown:
                raise ValueError(f"{what} channels not in media: {sorted(unknown)}")
        self._lift, self._roi_idx = [], []
        self._lags = np.arange(self.l_max)
        self._fam = Family(self.channels, dict(carryover or {}) | {c: "delayed" for c in (delayed or [])},
                           dict(saturation or {}) | {c: "s_curve" for c in (s_curve or [])}, time_varying, changepoints)
        self._set_shape_options(saturation_prior, saturate_first)
        self.alpha_prior = ({c: tuple(alpha_prior.get(c, (2.0, 2.0))) for c in self.channels}
                            if isinstance(alpha_prior, dict) else {c: tuple(alpha_prior) for c in self.channels})
        self._inputs = self.channels + [x for pair in self.reach_frequency.values() for x in pair]
        missing = [c for c in [target, date_col, geo_col] + self._inputs + self.controls if c not in data.columns]
        if missing:
            raise ValueError(f"columns not in data: {missing}")
        df = data.copy()
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.sort_values([geo_col, date_col]).reset_index(drop=True)
        self.data = df
        self.geos = list(dict.fromkeys(df[geo_col]))
        counts = df.groupby(geo_col)[date_col].nunique()
        if counts.nunique() != 1 or df.groupby(geo_col)[date_col].apply(lambda s: s.duplicated().any()).any():
            raise ValueError("every region needs the same periods, once each")
        self.dates = pd.DatetimeIndex(sorted(df[date_col].unique()))
        T, G, K, O = len(self.dates), len(self.geos), len(self.media), len(self.organic)
        self._T_fit = T
        self._set_calendar(self.dates, events)
        self._by_geo = [df.loc[df[geo_col] == g].reset_index(drop=True) for g in self.geos]
        Y = np.stack([d[target].to_numpy(dtype=float) for d in self._by_geo])                 # (G, T)
        S = np.stack([d[self.media].to_numpy(dtype=float) for d in self._by_geo])             # (G, T, K)
        A = np.stack([d[self._inputs].to_numpy(dtype=float) for d in self._by_geo])
        if np.any(A < 0) or not np.all(np.isfinite(A)) or not np.all(np.isfinite(Y)):
            raise ValueError("spend must be non-negative and target and spend complete")
        self._Y_raw, self._S_raw = Y, S
        self._y_g = Y.mean(axis=1)                                   # (G,)
        self._x_g = S.mean(axis=1); self._x_g[self._x_g == 0] = 1.0  # (G, K)
        self._o_g = np.array([[d[c].mean() or 1.0 for c in self.organic] for d in self._by_geo]).reshape(G, O)
        self._rf_stats, self._rf_geo, self._rf_ref = {}, {}, {}
        for c, (rcol, fcol) in self.reach_frequency.items():
            f = df[fcol].to_numpy(dtype=float)
            self._rf_stats[c] = (1.0, float(np.median(f[f > 0]) if np.any(f > 0) else 1.0))
            self._rf_geo[c] = [d[rcol].mean() or 1.0 for d in self._by_geo]
        self._Yn = Y / self._y_g[:, None]
        self._src_g = [self._geo_sources(d, g) for g, d in enumerate(self._by_geo)]
        # national series, used by the planner
        self.spend_raw = S.sum(axis=0)
        self.spend_scale = self.spend_raw.mean(axis=0); self.spend_scale[self.spend_scale == 0] = 1.0
        self.y_raw, self.y_scale = Y.sum(axis=0), 1.0
        self._spend_tot = self.spend_raw.sum(axis=0)
        self._share = S.sum(axis=1) / np.maximum(S.sum(axis=(0, 1)), 1e-12)          # (G, K) share of channel spend
        # pooled effect prior: ROAS ~ beta * 0.5 * y_g / x_g, so beta scale = roas * x_g / (0.5 * y_g), pooled
        ratio = np.median(self._x_g / self._y_g[:, None], axis=0)
        self._b_scale = ({c: float(roas_prior_scale) * ratio[j] / 0.5 for j, c in enumerate(self.media)}
                         | {c: 0.5 for c in self.organic})
        self._trend, self._harmonics, self._drift = bool(trend), int(yearly_seasonality), int(baseline_drift)
        self._ctrl_stats = []
        for c in self.controls:
            v = df[c].to_numpy(dtype=float)
            if not np.all(np.isfinite(v)):
                raise ValueError(f"control {c} contains missing values")
            self._ctrl_stats.append((float(v.mean()), float(v.std() or 1.0)))
        self._X = [self._design(d, 0) for d in self._by_geo]
        p = self._X[0].shape[1]
        sds = ([100.0] + ([10.0] if trend else []) + [10.0] * (2 * yearly_seasonality) + [10.0] * self._drift
               + [10.0] * len(self._event_cols) + [20.0] * len(self.controls))
        self._sd_b2 = np.array(sds) ** 2
        self._a0, self._an = 2.0, 2.0 + T / 2
        self._b0 = 0.1 * np.var(self._Yn, axis=1)                                    # (G,)
        self._XtX = [X.T @ X for X in self._X]
        self._Xty = [X.T @ y for X, y in zip(self._X, self._Yn)]
        self._yty = (self._Yn ** 2).sum(axis=1)
        # plug-in noise scale per region (from a rough fit), which sets the pooling prior in sigma units
        self._s_hat, left = np.empty(G), np.empty((G, T))
        for g in range(G):
            F = np.stack([s[1] @ (0.5 ** self._lags / (0.5 ** self._lags).sum()) for s in self._src_g[g]], axis=1)
            Z = np.column_stack([self._X[g], F / (F + 1.0)])
            coef, *_ = np.linalg.lstsq(Z, self._Yn[g], rcond=None)
            left[g] = self._Yn[g] - Z @ coef
            self._s_hat[g] = max(float(np.std(left[g])), 0.02)
        self._p = p
        self._shared = bool(shared_shocks) and G > 1
        if self._shared:
            self._set_shared_noise(_common_factor(np.corrcoef(left)))
        self._obs = self._parse_geo_tests(lift_tests) + [
            {"kind": "roi", "j": self.media.index(c), "value": float(m), "se": float(sd)}
            for c, (m, sd) in self.roi_priors.items()]
        self.gate_results, self.family_probabilities, self._draws = {}, {}, None

    # -------------------------------------------------------------- data in
    def _long_enough_for_shape(self) -> bool:
        return False  # the default was tested on national models only; shape="choose" still works here

    def _geo_sources(self, df, g) -> list:
        """Inputs of region g in its own units; the fitted window sets the units for later periods too."""
        out = []
        for j, c in enumerate(self.channels):
            if c in self.reach_frequency:
                rcol, fcol = self.reach_frequency[c]
                r, f = df[rcol].to_numpy(dtype=float) / self._rf_geo[c][g], df[fcol].to_numpy(dtype=float)
                out.append(("rf", self._lagged(r), self._lagged(f), *self._rf_ref.setdefault((g, c), (r, f))))
            else:
                scale = self._x_g[g, j] if j < len(self.media) else self._o_g[g, j - len(self.media)]
                out.append(("w", self._lagged(df[c].to_numpy(dtype=float) / scale)))
        return out

    def _parse_geo_tests(self, lift_tests) -> list:
        out = []
        for t in ([] if lift_tests is None else pd.DataFrame(lift_tests).to_dict("records")):
            c, given = t.get("channel"), lambda k: t.get(k) is not None and not (np.isscalar(t[k]) and pd.isna(t[k]))
            if c not in self.media:
                raise ValueError(f"lift test channel {c!r} is not in media")
            if given("share_changed"):
                raise ValueError("share_changed is for national models; give GeoMMM the treated regions as geos")
            geos = list(t["geos"]) if given("geos") else self.geos
            unknown = set(geos) - set(self.geos)
            if unknown:
                raise ValueError(f"lift test regions not in the data: {sorted(unknown)}")
            inside = np.where((self.dates >= pd.Timestamp(t["start"])) & (self.dates <= pd.Timestamp(t["end"])))[0]
            if len(inside) == 0:
                raise ValueError(f"lift test on {c} from {t['start']} to {t['end']} has no periods in the data")
            r0, r1, j = int(inside[0]), int(inside[-1]) + 1, self.media.index(c)
            gi = [self.geos.index(g) for g in geos]
            if given("factor"):
                factor = float(t["factor"])
            elif given("spend_change"):
                base = self._S_raw[gi, r0:r1, j].sum()
                if base <= 0:
                    raise ValueError(f"lift test on {c}: no spend in the test window to scale")
                factor = 1 + float(t["spend_change"]) / base
            else:
                raise ValueError("each lift test needs factor or spend_change")
            if factor < 0:
                raise ValueError("a lift test cannot reduce spend below zero")
            col = self.reach_frequency[c][0] if c in self.reach_frequency else c
            src = {}
            for g in gi:
                cf = self._by_geo[g].copy()
                v = cf[col].to_numpy(dtype=float).copy(); v[r0:r1] *= factor
                cf[col] = v
                src[g] = self._geo_sources(cf, g)[j]
            readout = int(t["readout"]) if given("readout") else self.l_max - 1
            out.append({"kind": "lift", "j": j, "src_cf": src, "rows": np.arange(r0, min(self._T_fit, r1 + readout)),
                        "value": float(t["lift"]), "se": float(t["se"])})
        return out

    # ---------------------------------------------------------------- model
    def _layout(self, fam):
        return [names + ["zt"] for names in MMM._layout(self, fam)]

    def _feature(self, P, fam, j, src, rows, scale=1.0):
        """Channel j's curve before its regional effect size, shape (rows, draws)."""
        return self._chan_eff({**P, "beta": np.ones_like(P["beta"])}, fam, j, src, rows, scale)

    def _features(self, P, fam, g, src=None, rows=None, scale=1.0):
        """Saturated carried-over input of region g, shape (draws, periods, channels)."""
        src = self._src_g[g] if src is None else src
        rows = np.arange(self._T_fit) if rows is None else rows
        return np.stack([self._feature(P, fam, j, src[j], rows, scale if j < len(self.media) else 1.0)
                         for j in range(len(self.channels))], axis=-1).transpose(1, 0, 2)

    def _geo_posterior(self, P, fam, g, F=None):
        """Per draw: A (precision), rhs, the effect-prior variance, and pieces of the evidence for region g."""
        F = self._features(P, fam, g) if F is None else F                         # (n, T, K)
        n, K, p = F.shape[0], F.shape[2], self._p
        mu = P["beta"]                                                            # (n, K), pooled effect
        v = (P["tau"] * mu / self._s_hat[g]) ** 2 + 1e-10                          # (n, K)
        X = self._X[g]
        A = np.zeros((n, p + K, p + K))
        A[:, :p, :p] = self._XtX[g] + np.diag(1 / self._sd_b2)
        XtF = X.T @ F                                                             # (n, p, K)
        A[:, :p, p:] = XtF; A[:, p:, :p] = XtF.transpose(0, 2, 1)
        A[:, p:, p:] = F.transpose(0, 2, 1) @ F + np.eye(K)[None] / v[:, None, :]
        rhs = np.concatenate([np.broadcast_to(self._Xty[g], (n, p)),
                              self._Yn[g] @ F + mu / v], axis=1)
        return A, rhs, v, mu

    # Shared shocks. In units of each region's noise scale s_g, the noise of a period is
    #     e[g] = l_g * (shock common to all) + sqrt(1 - l_g^2) * (its own),   correlation R = ll' + diag(1 - l^2),
    # with the loadings l fixed from a rough fit, like s_g. All regions are then one linear model, whose
    # baselines are the same for every draw and are integrated out once.
    def _set_shared_noise(self, loadings):
        self._load = loadings
        G, T, p = len(self.geos), self._T_fit, self._p
        R = np.outer(loadings, loadings); np.fill_diagonal(R, 1.0)
        W = np.linalg.inv(R)
        self._noise_chol = np.linalg.cholesky(R)
        Xall, Ys = np.concatenate(self._X, axis=1), self._Yn / self._s_hat[:, None]
        B = (Xall.T @ Xall) * np.kron(W, np.ones((p, p))) + np.diag(np.tile(1 / self._sd_b2, G))
        Wy = W @ Ys
        self._j = dict(W=W, Xall=Xall, Binv=np.linalg.inv(B), Wy=Wy, yy=float(np.sum(Ys * Wy)),
                       rb=np.concatenate([X.T @ w for X, w in zip(self._X, Wy)]), a0=2.0, b0=1.0, an=2.0 + G * T / 2)
        j = self._j
        j["bb"] = float(j["rb"] @ j["Binv"] @ j["rb"])
        j["const"] = (-G * T / 2 * np.log(2 * np.pi) - T / 2 * np.linalg.slogdet(R)[1] - T * np.sum(np.log(self._s_hat))
                      - 0.5 * np.linalg.slogdet(B)[1] - 0.5 * G * np.sum(np.log(self._sd_b2))
                      + j["a0"] * np.log(j["b0"]) + gammaln(j["an"]) - gammaln(j["a0"]))

    def _joint_posterior(self, P, fam):
        """All regions at once: precision S and mean m of the stacked effects (in noise units), the
        link C from effects to baselines, the scale term, the log evidence, and the features."""
        j, G, K, p = self._j, len(self.geos), len(self.channels), self._p
        F = [self._features(P, fam, g) for g in range(G)]
        Fall = np.concatenate(F, axis=2)                                           # (n, T, GK)
        mu = (P["beta"][:, None, :] / self._s_hat[None, :, None]).reshape(len(Fall), G * K)
        v = (np.repeat(P["tau"][:, None, :], G, axis=1).reshape(mu.shape) * mu) ** 2 + 1e-10
        C = (j["Xall"].T @ Fall) * np.kron(j["W"], np.ones((p, K)))                # (n, Gp, GK)
        CtB = C.transpose(0, 2, 1) @ j["Binv"]
        S = (Fall.transpose(0, 2, 1) @ Fall) * np.kron(j["W"], np.ones((K, K))) - CtB @ C
        S[:, np.arange(G * K), np.arange(G * K)] += 1 / v
        r = np.concatenate([j["Wy"][g] @ F[g] for g in range(G)], axis=1) + mu / v - CtB @ j["rb"]
        m = np.linalg.solve(S, r[..., None])[..., 0]
        sign, logdet = np.linalg.slogdet(S)
        bn = j["b0"] + 0.5 * (j["yy"] + np.sum(mu * mu / v, axis=1) - j["bb"] - np.sum(m * r, axis=1))
        ev = j["const"] - 0.5 * logdet - 0.5 * np.sum(np.log(v), axis=1) - j["an"] * np.log(np.maximum(bn, 1e-300))
        return S, m, C, bn, np.where((sign > 0) & (bn > 0), ev, -np.inf), F

    def _joint_tests(self, P, fam, F):
        """How each lift test and return prior weighs the stacked effects, shape (draws, tests, GK)."""
        return np.concatenate([self._obs_row(P, fam, g, F[g]) * self._s_hat[g] for g in range(len(self.geos))], axis=2)

    def _log_post_shared(self, Z, fam):
        if len(Z) > 500:                                                           # keep memory bounded
            return np.concatenate([self._log_post_shared(Z[i:i + 500], fam) for i in range(0, len(Z), 500)])
        P, lp = self._unpack_batch(Z, fam)
        with np.errstate(all="ignore"):
            try:
                S, m, _, bn, ev, F = self._joint_posterior(P, fam)
            except np.linalg.LinAlgError:
                return np.full(len(Z), -np.inf)
            total = lp + ev
            if self._obs:
                D = self._joint_tests(P, fam, F)
                cov = np.einsum("nmk,nkl->nml", D, np.linalg.solve(S, D.transpose(0, 2, 1))) * (bn / self._j["an"])[:, None, None]
                total = self._add_tests(total, np.einsum("nmk,nk->nm", D, m), cov)
        return np.where(np.isfinite(total), total, -np.inf)

    def _add_tests(self, total, pred, cov):
        """Add the log density of the lift tests and return priors given what the sales data predict for them."""
        M = len(self._obs)
        r = np.array([o["value"] for o in self._obs])[None] - pred
        S = cov + np.diag([o["se"] ** 2 for o in self._obs])[None]
        ok = np.isfinite(S).all(axis=(1, 2)) & np.isfinite(r).all(axis=1)
        S[~ok], r[~ok] = np.eye(M), 0.0
        _, ld = np.linalg.slogdet(S)
        total = total - M * _HALF_LOG_2PI - 0.5 * ld - 0.5 * np.einsum("nm,nm->n", r, np.linalg.solve(S, r[..., None])[..., 0])
        return np.where(ok, total, -np.inf)

    def _store_shared(self, fam, P, n_keep):
        G, K, p, j = len(self.geos), len(self.channels), self._p, self._j
        out = {k: [] for k in ("geo_beta", "geo_coef", "geo_s2")}
        LB = np.linalg.cholesky(j["Binv"])
        for i in range(0, n_keep, 500):
            Q = {k: (a[i:i + 500] if isinstance(a, np.ndarray) and a.ndim and len(a) == n_keep else a) for k, a in P.items()}
            S, m, C, bn, _, F = self._joint_posterior(Q, fam)
            n = len(m)
            s2 = bn / self.rng.standard_gamma(j["an"], n)
            cov = np.linalg.inv(S) * s2[:, None, None]
            L = np.linalg.cholesky(0.5 * (cov + cov.transpose(0, 2, 1)) + 1e-12 * np.eye(G * K))
            b = m + np.einsum("nkl,nl->nk", L, self.rng.standard_normal((n, G * K)))
            if self._obs:                          # condition the regional effects on the tests
                D, se = self._joint_tests(Q, fam, F), np.array([o["se"] for o in self._obs])
                DC = D @ cov
                r = (np.array([o["value"] for o in self._obs])[None] + se * self.rng.standard_normal((n, len(se)))
                     - np.einsum("nmk,nk->nm", D, b))
                k = np.linalg.solve(DC @ D.transpose(0, 2, 1) + np.diag(se ** 2), r[..., None])[..., 0]
                b = b + np.einsum("nmk,nm->nk", DC, k)
            base = (j["rb"] - np.einsum("npk,nk->np", C, b)) @ j["Binv"]
            base = base + (self.rng.standard_normal((n, G * p)) @ LB.T) * np.sqrt(s2)[:, None]
            out["geo_beta"].append(b.reshape(n, G, K) * self._s_hat[None, :, None])
            out["geo_coef"].append(base.reshape(n, G, p) * self._s_hat[None, :, None])
            out["geo_s2"].append(s2[:, None] * self._s_hat[None] ** 2)
        P.update({k: np.concatenate(v) for k, v in out.items()})
        self._draws, self._fam = P, fam
        self._roi_cache = self._roas_cache = self._level_cache = None

    def _noise_draws(self, rng, shape):
        """Standard normal noise with regions last, correlated across them when shocks are shared."""
        z = rng.standard_normal(shape + (len(self.geos),))
        return z @ self._noise_chol.T if self._shared else z

    @property
    def shared_noise(self) -> pd.Series | None:
        """Share of each region's noise variance that comes from shocks common to all regions;
        None unless ``shared_shocks=True``."""
        return pd.Series(self._load ** 2, index=pd.Index(self.geos, name=self.geo_col), name="shared") if self._shared else None

    def _obs_row(self, P, fam, g, F):
        """How each lift test and return prior weighs region g's effects, shape (draws, tests, channels)."""
        D = np.zeros((F.shape[0], len(self._obs), F.shape[2]))
        for m, o in enumerate(self._obs):
            j = o["j"]
            if o["kind"] == "roi":
                D[:, m, j] = F[:, :, j].sum(axis=1) * self._y_g[g] / self._spend_tot[j]
            elif g in o["src_cf"]:
                cf = self._feature(P, fam, j, o["src_cf"][g], o["rows"])
                D[:, m, j] = (cf.T - F[:, o["rows"], j]).sum(axis=1) * self._y_g[g]
        return D

    def _log_post_batch(self, Z, fam, shaped=None):
        fam = self._as_family(fam, shaped)
        if self._shared:
            return self._log_post_shared(np.atleast_2d(Z), fam)
        P, lp = self._unpack_batch(np.atleast_2d(Z), fam)
        total = np.array(lp, dtype=float)
        M = len(self._obs)
        if M:
            pred, cov_o = np.zeros((len(total), M)), np.zeros((len(total), M, M))
        with np.errstate(all="ignore"):
            for g in range(len(self.geos)):
                F = self._features(P, fam, g)
                A, rhs, v, mu = self._geo_posterior(P, fam, g, F)
                try:
                    mn = np.linalg.solve(A, rhs[..., None])[..., 0]
                    sign, logdet = np.linalg.slogdet(A)
                except np.linalg.LinAlgError:
                    return np.full(len(total), -np.inf)
                quad = np.sum(mu * mu / v, axis=1)
                bn = self._b0[g] + 0.5 * (self._yty[g] + quad - np.sum(mn * rhs, axis=1))
                logdet_v0 = np.sum(np.log(self._sd_b2)) + np.sum(np.log(v), axis=1)
                T = self._T_fit
                total = total + (-T / 2 * np.log(2 * np.pi) - 0.5 * logdet - 0.5 * logdet_v0
                                 + self._a0 * np.log(self._b0[g]) - self._an * np.log(np.maximum(bn, 1e-300))
                                 + gammaln(self._an) - gammaln(self._a0))
                total = np.where((sign > 0) & (bn > 0), total, -np.inf)
                if M:
                    D = self._obs_row(P, fam, g, F)
                    if D.any():
                        p = self._p
                        full = np.concatenate([np.zeros((len(D), M, p)), D], axis=2)
                        half = np.linalg.solve(A, full.transpose(0, 2, 1))              # (n, p+K, M)
                        pred += np.einsum("nmk,nk->nm", D, mn[:, p:])
                        cov_o += np.einsum("nmk,nkl->nml", full, half) * (bn / self._an)[:, None, None]
            if M:
                total = self._add_tests(total, pred, cov_o)
        return np.where(np.isfinite(total), total, -np.inf)

    _batch_above = 0

    def _fast_ok(self, fam):
        return False

    def _store_draws(self, fam, z, w, n_keep=1000):
        idx = self.rng.choice(len(w), n_keep, p=w)
        P, _ = self._unpack_batch(z[idx], fam)
        if self._shared:
            return self._store_shared(fam, P, n_keep)
        G, K, p, M = len(self.geos), len(self.channels), self._p, len(self._obs)
        betas, covs = np.empty((n_keep, G, K)), np.empty((n_keep, G, K, K))
        s2, rows, cross = np.empty((n_keep, G)), [], []
        for g in range(G):
            F = self._features(P, fam, g)
            A, rhs, v, mu = self._geo_posterior(P, fam, g, F)
            mn = np.linalg.solve(A, rhs[..., None])[..., 0]
            bn = self._b0[g] + 0.5 * (self._yty[g] + np.sum(mu * mu / v, axis=1) - np.sum(mn * rhs, axis=1))
            cov = np.linalg.inv(A)[:, p:, p:] * (bn / self._an)[:, None, None]
            L = np.linalg.cholesky(cov + 1e-12 * np.eye(K))
            e = self.rng.standard_normal((n_keep, K))
            f = 2 * self._an / self.rng.chisquare(2 * self._an, n_keep)
            t = e * np.sqrt(f)[:, None]
            betas[:, g, :] = mn[:, p:] + np.einsum("nkl,nl->nk", L, t)
            covs[:, g], s2[:, g] = cov * f[:, None, None], bn / self._an * f
            cross.append(A[:, :p, p:].copy())
            if M:
                rows.append(self._obs_row(P, fam, g, F))
        rng = np.random.default_rng(self.seed + 53)
        if M:                                      # condition the regional effects on the tests
            se = np.array([o["se"] for o in self._obs])
            S = sum(np.einsum("nmk,nkl,nql->nmq", D, covs[:, g], D) for g, D in enumerate(rows)) + np.diag(se ** 2)
            r = (np.array([o["value"] for o in self._obs])[None] + se * rng.standard_normal((n_keep, M))
                 - sum(np.einsum("nmk,nk->nm", D, betas[:, g]) for g, D in enumerate(rows)))
            k = np.linalg.solve(S, r[..., None])[..., 0]
            for g, D in enumerate(rows):
                betas[:, g] += np.einsum("nkl,nml,nm->nk", covs[:, g], D, k)
        coef = np.empty((n_keep, G, p))            # baselines given the effects
        for g in range(G):
            Vb = np.linalg.inv(self._XtX[g] + np.diag(1 / self._sd_b2))
            m = (self._Xty[g][None] - np.einsum("npk,nk->np", cross[g], betas[:, g])) @ Vb
            coef[:, g] = m + (rng.standard_normal((n_keep, p)) @ np.linalg.cholesky(Vb).T) * np.sqrt(s2[:, g])[:, None]
        P["geo_beta"], P["geo_coef"], P["geo_s2"] = betas, coef, s2
        self._draws, self._fam = P, fam
        self._roi_cache = self._roas_cache = self._level_cache = None

    # -------------------------------------------------------------- results
    def _geo_contrib(self, scale: float = 1.0, P=None) -> np.ndarray:
        """Contribution per draw, region, period and channel in target units, shape (n, G, T, K)."""
        d = self._draws if P is None else P
        return np.stack([self._features(d, self._fam, g, scale=scale) * d["geo_beta"][:, g, None, :] * self._y_g[g]
                         for g in range(len(self.geos))], axis=1)

    def _roas_from(self, P, rng):
        z = rng.standard_normal((len(P["beta"]), len(self.geos), len(self.channels)))
        P = {**P, "geo_beta": P["beta"][:, None, :] * (1 + P["tau"][:, None, :] * z)}
        return self._geo_contrib(P=P)[..., :len(self.media)].sum(axis=(1, 2)) / self._spend_tot

    def _period_contrib(self):
        c = self._geo_contrib()[..., :len(self.media)].sum(axis=1)
        return c.transpose(1, 0, 2), self.spend_raw

    def roas_draws(self) -> dict:
        self._require_fit()
        if getattr(self, "_roas_cache", None) is None:
            km = len(self.media)
            c = self._geo_contrib()[..., :km]
            m = c.sum(axis=(1, 2))
            bumped = self._geo_contrib(1.01)[..., :km].sum(axis=(1, 2))
            by_geo = c.sum(axis=2) / np.maximum(self._S_raw.sum(axis=1), 1e-12)[None]
            self._roas_cache = {"roas": m / self._spend_tot, "mroas": (bumped - m) / (0.01 * self._spend_tot),
                                "share": m / self.y_raw.sum(), "by_geo": by_geo}
        return self._roas_cache

    def get_roi(self, by_geo: bool = False) -> pd.DataFrame:
        """National return on spend per channel (all regions), or one row per region and channel."""
        self._require_fit()
        r = self.roas_draws()
        if not by_geo:
            return MMM.get_roi(self)
        rows = []
        for g, geo in enumerate(self.geos):
            for j, c in enumerate(self.media):
                v = r["by_geo"][:, g, j]
                rows.append({self.geo_col: geo, "channel": c, "spend": self._S_raw[g, :, j].sum(),
                             "roas_mean": v.mean(), "roas_p05": np.quantile(v, 0.05), "roas_p95": np.quantile(v, 0.95)})
        return pd.DataFrame(rows)

    def pooling(self) -> pd.DataFrame:
        """Per channel: pooled effect and spread across regions (tau, as a share of the pooled effect)."""
        self._require_fit()
        d = self._draws
        return pd.DataFrame({"tau_mean": d["tau"].mean(0), "tau_p05": np.quantile(d["tau"], 0.05, axis=0),
                             "tau_p95": np.quantile(d["tau"], 0.95, axis=0),
                             "negative_effect_share": (d["geo_beta"] < 0).mean(axis=(0, 1))},
                            index=pd.Index(self.channels, name="channel"))

    def contributions(self) -> pd.DataFrame:
        """Posterior-mean contribution per region, period and channel (long format)."""
        self._require_fit()
        c = self._geo_contrib().mean(axis=0)
        rows = []
        for g, geo in enumerate(self.geos):
            part = pd.DataFrame(c[g], columns=self.channels)
            part.insert(0, self.date_col, self.dates); part.insert(1, self.geo_col, geo)
            rows.append(part)
        return pd.concat(rows, ignore_index=True)

    def decompose(self, by_geo: bool = False) -> pd.DataFrame:
        """Fitted sales split into baseline, events, controls and channels, summed over regions or one block per region."""
        self._needs_baselines()
        c, parts = self._geo_contrib().mean(axis=0), []
        for g, geo in enumerate(self.geos):
            base, drivers = self._split_design(self._X[g], self._draws["geo_coef"][:, g].mean(axis=0))
            d = pd.DataFrame({self.date_col: self.dates, self.geo_col: geo, "actual": self._Y_raw[g], "baseline": base * self._y_g[g],
                              **{k: v * self._y_g[g] for k, v in drivers.items()},
                              **{ch: c[g, :, j] for j, ch in enumerate(self.channels)}})
            d["fitted"] = d[["baseline", *drivers, *self.channels]].sum(axis=1)
            parts.append(d)
        out = pd.concat(parts, ignore_index=True)
        if not by_geo:
            out = out.drop(columns=self.geo_col).groupby(self.date_col, as_index=False).sum()
        out["residual"] = out["actual"] - out["fitted"]
        return out

    def _needs_baselines(self):
        self._require_fit()
        if "geo_coef" not in self._draws:
            raise RuntimeError("this model was saved before Papilon 1.3; refit it to use forecasts and decompositions")

    def _curve(self, xs, P=None, fam=None):
        """National steady-state contribution per draw and channel at scaled national spend xs,
        with each channel's spend split across regions in its historical shares."""
        P = self._draws if P is None else P
        fam = self._fam if fam is None else fam
        n, K = len(P["beta"]), len(self.media)
        xs = np.broadcast_to(np.asarray(xs, dtype=float), (n, K))
        out = np.zeros((n, K))
        for j, c in enumerate(self.media):
            now = self._mult_now(P, j, fam)
            for g in range(len(self.geos)):
                xg = xs[:, j] * self.spend_scale[j] * self._share[g, j] / self._x_g[g, j]
                out[:, j] += P["geo_beta"][:, g, j] * self._saturate(xg[None, :], P, j, fam.sat[c])[0] * now * self._y_g[g]
        return out

    def response_curve(self, channel: str, spend_levels) -> pd.DataFrame:
        """National steady-state contribution at constant spend levels, split across regions in historical shares."""
        self._require_fit()
        j, lv = self.media.index(channel), np.asarray(spend_levels, dtype=float)
        unit = np.eye(len(self.media))[j]
        r = np.stack([self._curve(unit * v / self.spend_scale[j])[:, j] for v in lv], axis=1)
        return pd.DataFrame({"spend": lv, "contribution_mean": r.mean(0),
                             "contribution_p05": np.quantile(r, 0.05, axis=0), "contribution_p95": np.quantile(r, 0.95, axis=0)})

    def parameters(self) -> pd.DataFrame:
        self._require_fit()
        d, fam = self._draws, self._fam
        with np.errstate(all="ignore"):
            alpha = [np.nanmean(d["alpha"][:, j]) if np.isfinite(d["alpha"][:, j]).any() else np.nan for j in range(len(self.channels))]
        out = pd.DataFrame({"carryover": [fam.carry[c] for c in self.channels],
                            "saturation": [fam.sat[c] for c in self.channels], "alpha": alpha,
                            "half_saturation_share_of_usual_spend": d["half_sat"].mean(0),
                            "pooled_effect": d["beta"].mean(0), "tau": d["tau"].mean(0)},
                           index=pd.Index(self.channels, name="channel"))
        if fam.tv or fam.cps:
            out["effect_change"] = [float(self._mult_now(d, j).mean() - 1) for j in range(len(self.channels))]
        if self.reach_frequency:
            out["optimal_frequency"] = [float(np.median(d["rf_k"][:, j] * np.maximum(d["rf_s"][:, j] - 1, 1e-6) ** (1 / d["rf_s"][:, j])))
                                        if c in self.reach_frequency else np.nan for j, c in enumerate(self.channels)]
        return out

    # ---------------------------------------------------------- forward planning
    def _predict(self, future: pd.DataFrame, seed: int | None = None, n: int | None = None) -> dict:
        """Predictive draws per region for new periods: draws and effects shaped (periods, draws, regions, ...)."""
        self._needs_baselines()
        miss = [c for c in self._inputs + [self.geo_col, self.date_col] if c not in future.columns]
        if miss:
            raise ValueError(f"future periods need columns {miss}")
        f = future.copy(); f[self.date_col] = pd.to_datetime(f[self.date_col])
        d, T = self._draws, self._T_fit
        dates = pd.DatetimeIndex(sorted(f[self.date_col].unique()))
        rng = np.random.default_rng(self.seed + 1 if seed is None else seed)
        draws, effects = [], []
        noise = self._noise_draws(rng, (len(d["beta"]), len(dates))) if self._shared else None
        for g, geo in enumerate(self.geos):
            fg = f[f[self.geo_col] == geo].sort_values(self.date_col).reset_index(drop=True)
            if list(fg[self.date_col]) != list(dates):
                raise ValueError(f"region {geo} needs one row for every future period")
            both = pd.concat([self._by_geo[g][self._inputs], fg[self._inputs]], ignore_index=True)
            F = self._features(d, self._fam, g, self._geo_sources(both, g), np.arange(T, T + len(fg)))
            eff = F * d["geo_beta"][:, g, None, :]                                   # (n, h, K)
            mean = d["geo_coef"][:, g] @ self._design(fg, T).T + eff.sum(axis=2)
            e = rng.standard_normal(mean.shape) if noise is None else noise[:, :, g]
            draws.append((mean + e * np.sqrt(d["geo_s2"][:, g])[:, None]).T * self._y_g[g])
            effects.append(eff.transpose(1, 0, 2) * self._y_g[g])
        return {"dates": dates, "draws": np.stack(draws, axis=2), "effects": np.stack(effects, axis=2)}

    def _total_forecast(self, test):
        y = test.groupby(self.date_col)[self.target].sum().sort_index().to_numpy(dtype=float)
        return self._predict(test, seed=self.seed + 1)["draws"].sum(axis=2), y

    def future_frame(self, periods: int, spend: dict | None = None, controls: dict | None = None, start=None) -> pd.DataFrame:
        """Future periods for every region, for :meth:`forecast`.

        ``spend`` maps channels to national spend per period (a number or one value per
        period), split across regions in their historical shares. Channels left out
        continue at each region's average. ``controls`` apply to every region.
        """
        dates = pd.date_range(self.dates[-1] + self._step if start is None else pd.Timestamp(start), periods=periods, freq=self._step)
        spend, controls, rows = dict(spend or {}), dict(controls or {}), []
        for g, geo in enumerate(self.geos):
            h = self._by_geo[g]
            out = pd.DataFrame({self.date_col: dates, self.geo_col: geo})
            for j, c in enumerate(self.channels):
                v = np.asarray(spend[c], dtype=float) if c in spend else None
                share = self._share[g, j] if j < len(self.media) else h[c].sum() / max(self.data[c].sum(), 1e-12)
                out[c] = np.broadcast_to(h[c].mean() if v is None else v * share, (periods,)).copy()
            for c, (rcol, fcol) in self.reach_frequency.items():
                out[rcol] = h[rcol].mean() * out[c] / max(h[c].mean(), 1e-12)
                out[fcol] = h[fcol].mean()
            for c in self.controls:
                out[c] = np.broadcast_to(np.asarray(controls.get(c, h[c].mean()), dtype=float), (periods,)).copy()
            rows.append(out)
        return pd.concat(rows, ignore_index=True)

    def forecast(self, future: pd.DataFrame, by_geo: bool = False) -> pd.DataFrame:
        """Forecast future periods under a spend plan, over all regions or for each one. See :meth:`papilon.MMM.forecast`."""
        p = self._predict(future)

        def table(draws, eff):
            return pd.DataFrame({self.date_col: p["dates"], "predicted": draws.mean(axis=1),
                                 "p05": np.quantile(draws, 0.05, axis=1), "p95": np.quantile(draws, 0.95, axis=1),
                                 **{c: eff[:, :, j].mean(axis=1) for j, c in enumerate(self.channels)}})
        tot = p["draws"].sum(axis=2)
        if by_geo:
            out = pd.concat([table(p["draws"][:, :, g], p["effects"][:, :, g]).assign(**{self.geo_col: geo})
                             for g, geo in enumerate(self.geos)], ignore_index=True)
        else:
            out = table(tot, p["effects"].sum(axis=2))
        out.attrs["total_draws"] = tot.sum(axis=0)
        return out

    def backtest(self, holdout: int = 13, n_starts: int = 2) -> pd.DataFrame:
        """Refit without the last ``holdout`` periods and forecast the total of all regions. See :meth:`papilon.MMM.backtest`."""
        self._require_fit()
        h, T = int(holdout), self._T_fit
        if not 1 <= h <= T - max(26, 2 * self._p):
            raise ValueError("holdout leaves too few periods to fit")
        cut = self.dates[T - h]
        m = self._clone(self.data[self.data[self.date_col] < cut].reset_index(drop=True)).fit(n_starts=n_starts)
        test = self.data[self.data[self.date_col] >= cut]
        draws, actual = m._total_forecast(test)
        reg = m._predict(test, seed=self.seed + 1)["draws"].mean(axis=1)               # (h, G)
        out = pd.DataFrame({self.date_col: self.dates[T - h:], "actual": actual, "predicted": draws.mean(axis=1),
                            "p05": np.quantile(draws, 0.05, axis=1), "p95": np.quantile(draws, 0.95, axis=1)})
        lag = int(round(self.period))
        naive = self.y_raw[T - h - lag: T - lag] if T - h - lag >= 0 else np.full(h, self.y_raw[:T - h].mean())
        mape = lambda p, a: float(np.mean(np.abs(p - a) / np.abs(a)))
        out.attrs["summary"] = {"holdout": h, "mape": mape(out.predicted.to_numpy(), actual), "naive_mape": mape(naive, actual),
                                "coverage_90": float(np.mean((actual >= out.p05) & (actual <= out.p95))),
                                "mape_by_region": {g: mape(reg[:, i], self._Y_raw[i, T - h:]) for i, g in enumerate(self.geos)}}
        return out

    def monitor(self, new_data: pd.DataFrame, coverage_alert: float = 0.7, z_alert: float = 1.0) -> dict:
        """Check new periods against the forecast, for the total and each region. See :meth:`papilon.MMM.monitor`."""
        new = new_data.copy(); new[self.date_col] = pd.to_datetime(new[self.date_col])
        p = self._predict(new)
        actual = np.stack([new[new[self.geo_col] == g].sort_values(self.date_col)[self.target].to_numpy(dtype=float) for g in self.geos], axis=1)
        tot, act = p["draws"].sum(axis=2), actual.sum(axis=1)
        lo, hi = np.quantile(tot, [0.05, 0.95], axis=1)
        z = (act - tot.mean(axis=1)) / np.maximum(tot.std(axis=1), 1e-12)
        zg = ((actual - p["draws"].mean(axis=1)) / np.maximum(p["draws"].std(axis=1), 1e-12)).mean(axis=0)
        cover = float(np.mean((act >= lo) & (act <= hi)))
        seen, now = self.data.groupby(self.geo_col)[self.media].max(), new.groupby(self.geo_col)[self.media].max()
        outside = [f"{c} in {g}" for g in self.geos for c in self.media if now.loc[g, c] > 1.25 * seen.loc[g, c]]
        alerts = [f"only {cover:.0%} of new periods fell inside the 90% interval"] if cover < coverage_alert else []
        if abs(z.mean()) > z_alert:
            alerts.append(f"actuals run {'above' if z.mean() > 0 else 'below'} the forecast by {abs(z.mean()):.1f} standard deviations on average")
        alerts += [f"{g} runs {'above' if v > 0 else 'below'} its forecast by {abs(v):.1f} standard deviations" for g, v in zip(self.geos, zg) if abs(v) > 1.5 * z_alert]
        alerts += [f"{o} spend went more than 25% above anything in the fitted data" for o in outside]
        return {"periods": len(act), "coverage_90": cover, "mean_z": float(z.mean()), "mean_z_by_region": dict(zip(self.geos, map(float, zg))),
                "outside_support": outside, "alerts": alerts, "refit_recommended": bool(alerts),
                "detail": pd.DataFrame({self.date_col: p["dates"], "actual": act, "predicted": tot.mean(axis=1), "p05": lo, "p95": hi, "z": z})}

    def optimize_regions(self, total: float, max_change: float | None = 0.5, prices: dict | None = None, points: int = 41) -> pd.DataFrame:
        """Allocate a national per-period budget across regions and channels together.

        Maximizes expected steady-state contribution with each region and channel held
        within ``max_change`` of its current share of the budget (None allows 0 to 3
        times). Returns one row per region and channel. ``attrs["summary"]`` has the
        expected gain over the current split, its 90% range and the chance of a gain.
        """
        self._require_fit()
        P, K = self._draws, len(self.media)
        price = np.array([float((prices or {}).get(c, 1.0)) for c in self.media])
        hist = self._S_raw.mean(axis=1)                                            # (G, K)
        cur = hist / hist.sum() * total
        lo = cur * (1 - max_change) if max_change is not None else np.zeros_like(cur)
        hi = cur * (1 + max_change) if max_change is not None else 3 * cur

        def value(g, j, x):                                                        # (points,) -> (draws, points)
            ad = np.repeat((np.atleast_1d(x) / price[j] / self._x_g[g, j])[:, None], len(P["beta"]), axis=1)
            s = self._saturate(ad, P, j, self._fam.sat[self.media[j]])
            return (P["geo_beta"][:, g, j] * self._mult_now(P, j) * s).T * self._y_g[g]
        plan, steps = lo.copy(), []
        for g in range(len(self.geos)):
            for j in range(K):
                if hi[g, j] <= lo[g, j]:
                    continue
                xs = np.linspace(lo[g, j], hi[g, j], points)
                v = value(g, j, xs).mean(axis=0)
                i = 0                                                              # upper concave envelope
                while i < points - 1:
                    s = (v[i + 1:] - v[i]) / (xs[i + 1:] - xs[i])
                    k = i + 1 + int(np.argmax(s))
                    steps.append((s[k - i - 1], xs[k] - xs[i], g, j)); i = k
        left = total - plan.sum()
        for slope, width, g, j in sorted(steps, key=lambda t: -t[0]):
            take = min(width, left)
            if take <= 1e-12:
                break
            plan[g, j] += take; left -= take
        rows, gain = [], 0.0
        for g, geo in enumerate(self.geos):
            for j, c in enumerate(self.media):
                a, b = value(g, j, [cur[g, j], plan[g, j]]).T
                gain = gain + b - a
                rows.append({self.geo_col: geo, "channel": c, "current_spend": cur[g, j], "optimal_spend": plan[g, j],
                             "change_in_spend": plan[g, j] - cur[g, j], "current_contribution": a.mean(), "optimal_contribution": b.mean()})
        out = pd.DataFrame(rows)
        out.attrs["summary"] = {"expected_lift": float(gain.mean()), "lift_p05": float(np.quantile(gain, 0.05)),
                                "lift_p95": float(np.quantile(gain, 0.95)), "prob_better": float(np.mean(gain > 0))}
        return out

    def _flight_value(self, j, x):
        P, fam, c, out = self._draws, self._fam, self.media[j], 0.0
        for g in range(len(self.geos)):
            src = ("w", self._lagged(x * self._share[g, j] / self._x_g[g, j]))
            f = self._feature(P, Family(self.channels, fam.carry, fam.sat), j, src, np.arange(len(x)))
            out = out + (f * P["geo_beta"][:, g, j]).sum(axis=0) * self._y_g[g]
        return out * self._mult_now(P, j)

    # -------------------------------------------------------- checking the model
    def _simulated_worlds(self, n_worlds, rng, confounded):
        self._needs_baselines()
        d = self._draws
        pick = rng.choice(len(d["beta"]), n_worlds, replace=False)
        truth, out = {k: v[pick] for k, v in d.items()}, []
        c = self._geo_contrib(P=truth)                                               # (worlds, G, T, K)
        for w in range(n_worlds):
            df, tw = self.data.copy(), {k: v[w: w + 1] for k, v in truth.items()}
            noise = self._noise_draws(rng, (self._T_fit,)) if self._shared else None
            for g, geo in enumerate(self.geos):
                e = rng.normal(size=self._T_fit) if noise is None else noise[:, g]
                y = ((self._X[g] @ truth["geo_coef"][w, g] + e * np.sqrt(truth["geo_s2"][w, g])) * self._y_g[g]
                     + c[w, g].sum(axis=1))
                for ch, strength in confounded.items():
                    x = self._S_raw[g, :, self.media.index(ch)]
                    y = y + strength * self._Y_raw[g].std() * (x - x.mean()) / (x.std() or 1.0)
                df.loc[df[self.geo_col] == geo, self.target] = y
            roas = c[w, :, :, :len(self.media)].sum(axis=(0, 1)) / self._spend_tot
            out.append((df, roas, lambda x, tw=tw: float(self._curve(np.asarray(x, dtype=float) / self.spend_scale, P=tw).sum())))
        return out

    def posterior_curves(self, *a, **k):
        raise NotImplementedError("a regional model has one curve per region; use response_curve for the national curve")
