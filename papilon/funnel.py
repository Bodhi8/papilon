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
"""Effects that travel through a funnel, and channels split into their campaigns."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .mmm.model import MMM

__all__ = ["FunnelMMM", "split_channel"]


class FunnelMMM:
    """Direct and indirect returns when media works partly through a step in between.

    Television may sell little directly but raise branded search, site visits or
    awareness, which then sell. A model that includes the step as a control takes that
    share away from television; one that leaves it out cannot show the path. This fits
    one model for each step and one for the outcome, and adds the paths up:

        total effect = direct effect + (effect on the step) * (outcome per unit of the step)

    Parameters
    ----------
    data, target, media, date_col, controls : as :class:`papilon.MMM`.
    through : dict mapping each step's column to the channels that can move it,
        for example ``{"brand_searches": ["tv", "video"]}``. Steps are unpaid measures.
    step_controls : optional controls per step (default: the outcome's controls).
    model_kwargs : other :class:`papilon.MMM` settings, used for every model.

    The indirect share is causal only if nothing left out moves both the step and the
    outcome. A demand control in ``controls`` matters more here than in a plain model.
    """

    def __init__(self, data: pd.DataFrame, target: str, media: list[str], date_col: str, through: dict,
                 controls: list[str] | None = None, step_controls: dict | None = None, model_kwargs: dict | None = None):
        kw, controls = dict(model_kwargs or {}), list(controls or [])
        if kw.get("link", "identity") != "identity":
            raise ValueError('funnel models support link="identity" only')
        self.media, self.through = list(media), {k: list(v) for k, v in through.items()}
        if not self.through:
            raise ValueError("name at least one step in through")
        for step, chans in self.through.items():
            unknown = set(chans) - set(media)
            if unknown:
                raise ValueError(f"channels moving {step} are not in media: {sorted(unknown)}")
        if set(self.through) & set(controls):
            raise ValueError("a step cannot also be a control")
        per_model = ("lift_tests", "roi_priors", "carryover", "saturation", "saturation_prior", "reach_frequency", "changepoints", "alpha_prior")

        def only(chans):
            out = {k: v for k, v in kw.items() if k not in ("lift_tests", "roi_priors", "organic")}
            for k in per_model[2:]:
                if isinstance(out.get(k), dict):
                    out[k] = {c: v for c, v in out[k].items() if c in chans}
            for k in ("delayed", "s_curve", "time_varying", "saturate_first"):
                if out.get(k):
                    out[k] = [c for c in out[k] if c in chans]
            return out
        self.steps = {s: MMM(data, s, ch, date_col, controls=list((step_controls or {}).get(s, controls)), **only(ch))
                      for s, ch in self.through.items()}
        self.outcome = MMM(data, target, self.media, date_col, controls=controls + list(self.through), **kw)
        self.values: dict = {}

    def fit(self, **kwargs) -> "FunnelMMM":
        self.outcome.fit(**kwargs)
        for m in self.steps.values():
            m.fit(**kwargs)
        o = self.outcome
        rng = np.random.default_rng(o.seed + 71)
        mn, bn = o._marginal_parts(o.y[:, None] - o._effects(o._draws).sum(axis=2))
        n, k = mn.shape[1], len(o.controls)
        L = np.linalg.cholesky(o._vn)
        t = (L @ rng.standard_normal(mn.shape)) * np.sqrt(bn / o._an) * np.sqrt(2 * o._an / rng.chisquare(2 * o._an, n))
        coef = (mn + t)[len(mn) - k:]
        for i, c in enumerate(o.controls):
            if c in self.steps:
                self.values[c] = coef[i] * o.y_scale / float(o.data[c].std(ddof=0) or 1.0)
        return self

    def _parts(self):
        if not self.values:
            raise RuntimeError("call fit() first")
        o = self.outcome
        n, spend = len(o._draws["beta"]), o.spend_raw.sum(axis=0)
        direct = (o._effects(o._draws)[:, :, :len(o.media)].sum(axis=0) * o.y_scale) / spend
        rng, paths = np.random.default_rng(o.seed + 73), {}
        for s, m in self.steps.items():
            pick = rng.integers(0, len(m._draws["beta"]), n)
            c = m._effects(m._draws)[:, pick].sum(axis=0) * m.y_scale
            for j, ch in enumerate(m.media):
                paths[ch, s] = c[:, j] * self.values[s] / spend[o.media.index(ch)]
        return direct, paths

    def get_roi(self) -> pd.DataFrame:
        """Return on spend per channel: direct, through the steps, and in total with 90% ranges."""
        direct, paths = self._parts()
        rows = []
        for j, c in enumerate(self.media):
            ind = sum((v for (ch, _), v in paths.items() if ch == c), np.zeros(len(direct)))
            tot = direct[:, j] + ind
            rows.append({"channel": c, "direct_roas": direct[:, j].mean(), "indirect_roas": ind.mean(), "total_roas": tot.mean(),
                         "total_p05": np.quantile(tot, 0.05), "total_p95": np.quantile(tot, 0.95),
                         "indirect_share": ind.mean() / tot.mean() if tot.mean() else 0.0})
        return pd.DataFrame(rows).set_index("channel")

    def paths(self) -> pd.DataFrame:
        """Each channel's return through each step, with a 90% range."""
        _, paths = self._parts()
        return pd.DataFrame([{"channel": c, "through": s, "roas": v.mean(), "p05": np.quantile(v, 0.05), "p95": np.quantile(v, 0.95)}
                             for (c, s), v in paths.items()])

    def step_values(self) -> pd.DataFrame:
        """Outcome per extra unit of each step, with a 90% range."""
        self._parts()
        return pd.DataFrame({s: {"outcome_per_unit": v.mean(), "p05": np.quantile(v, 0.05), "p95": np.quantile(v, 0.95),
                                 "prob_positive": (v > 0).mean()} for s, v in self.values.items()}).T


def split_channel(model: MMM, channel: str, campaigns: pd.DataFrame, spread: float = 0.3, n_draws: int = 400,
                  seed: int = 0) -> pd.DataFrame:
    """Return on spend for the campaigns inside one channel of a fitted model.

    ``campaigns`` has one column per campaign and one row per period of the model's data.
    Each campaign starts from the channel's own return, give or take ``spread`` (the
    prior standard deviation of a campaign's return as a share of the channel's), and moves
    away only as far as its timing supports. Campaign contributions are scaled so they add up to
    the channel's. ``learned`` is how much of the prior spread the data removed: near
    zero means the split is the channel average and nothing more.
    """
    model._require_fit()
    if type(model) is not MMM:
        raise TypeError("split_channel works on a fitted papilon.MMM")
    model._needs_identity("split_channel")
    if channel in model.reach_frequency:
        raise ValueError("split_channel does not cover reach and frequency channels")
    j = model.media.index(channel)
    S = campaigns.to_numpy(dtype=float)
    if S.shape[0] != len(model.data):
        raise ValueError(f"campaigns needs one row per period of the model's data ({len(model.data)})")
    if np.any(S < 0) or not np.all(np.isfinite(S)):
        raise ValueError("campaign spend must be complete and non-negative")
    off = abs(S.sum() / max(model.spend_raw[:, j].sum(), 1e-12) - 1)
    if off > 0.02:
        raise ValueError(f"campaign spend adds up to {S.sum():,.0f}, the channel to {model.spend_raw[:, j].sum():,.0f}; include every campaign")
    rng = np.random.default_rng(seed)
    d = model._draws
    n = min(n_draws, len(d["beta"]))
    P = {k: v[rng.choice(len(d["beta"]), n, replace=False)] for k, v in d.items()}
    eff = model._effects(P)                                               # (T, n, K)
    kern = model._kernel(P, j, model._fam.carry[channel])
    K, T = S.shape[1], S.shape[0]
    ad = np.stack([model._lagged(S[:, k]) @ kern.T for k in range(K)], axis=2)       # (T, n, campaigns)
    share = ad / np.maximum(ad.sum(axis=2, keepdims=True), 1e-12)
    roas, sds = np.empty((n, K)), np.empty((n, K))
    Vn, X = model._vn, model._white(model._base_x)
    for i in range(n):
        C = share[:, i] * eff[:, i, j][:, None]                           # contribution of each campaign at the channel's return
        total = C.sum(axis=0)
        r, C = model._white(model.y - eff[:, i].sum(axis=1)), model._white(C)
        MC, Mr = C - X @ (Vn @ (X.T @ C)), r - X @ (Vn @ (X.T @ r))        # baseline removed
        s2 = max(float(r @ Mr) / T, 1e-12)
        V = np.linalg.inv(C.T @ MC / s2 + np.eye(K) / spread ** 2)
        m = V @ (C.T @ Mr / s2)
        mult = np.maximum(1 + m + np.linalg.cholesky(V) @ rng.standard_normal(K), 0)
        c = total * mult
        roas[i] = c * eff[:, i, j].sum() / max(c.sum(), 1e-12) * model.y_scale / np.maximum(S.sum(axis=0), 1e-12)
        sds[i] = np.sqrt(np.diag(V))
    learned = 1 - (sds / spread).mean(axis=0)
    return pd.DataFrame({"spend": S.sum(axis=0), "roas_mean": roas.mean(axis=0), "roas_p05": np.quantile(roas, 0.05, axis=0),
                         "roas_p95": np.quantile(roas, 0.95, axis=0), "learned": learned,
                         "prob_above_channel": (roas > (eff[:, :, j].sum(axis=0) * model.y_scale / S.sum())[:, None]).mean(axis=0)},
                        index=pd.Index(campaigns.columns, name="campaign"))
