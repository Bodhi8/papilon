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
"""Marketing mix models with a mediator: when part of a channel's effect runs through another variable.

Branded search volume is the usual case. TV and online video raise branded
searches, and branded searches raise sales; search volume also drives paid search
spend, so it is a confounder for paid search. In one equation the variable has to
be either in the model or out of it, and either choice gets one channel wrong:

* as a control (the usual advice for search) it holds search volume at its
  observed level when the model asks what TV did, which removes the part of TV's
  effect that runs through search;
* left out, it lets paid search take credit for demand it did not create.

:class:`MediatedMMM` fits two linked models instead. The mediator model explains
the mediator (search volume) with the channels that drive it; the outcome model
explains sales with every channel and the mediator as a control. A channel's
total effect is then read as ``do(channel = 0)``: its direct effect in the outcome
model plus the change in sales that follows from the change it made in the
mediator, computed draw by draw so both models' uncertainty carries into the
answer.

Because the mediator is observed, the two models share no parameters and the
likelihood factors into the two equations, so fitting them separately and pairing
their posterior draws gives the joint posterior, not an approximation to it.

The estimand is each channel's effect with every other channel's spend held as it
ran, the same as :class:`papilon.MMM`. If a budget is tied to the mediator (paid
search bids on every branded query), cutting TV would also lower that spend; that
further path is not included.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .model import MMM

__all__ = ["MediatedMMM"]


class MediatedMMM:
    """Two linked marketing mix models: channels -> mediator, and mediator plus channels -> outcome.

    Parameters
    ----------
    data : DataFrame with one row per period.
    target : outcome column (sales).
    media : paid channel spend columns for the outcome model.
    date_col : column with the period dates.
    mediator : column with the mediator (branded search volume, an index is fine).
    mediator_media : the channels that drive the mediator (default: all of
        ``media``). Channels whose spend follows the mediator, such as paid search,
        belong in ``media`` only.
    controls : non-media controls for the outcome model. The mediator is added to
        them automatically.
    mediator_controls : non-media controls for the mediator model.
    mediator_kwargs : further settings for the mediator model (passed to
        :class:`papilon.MMM`). Its effect prior defaults to ``roas_prior_scale=None``,
        a scale relative to the mediator's mean, because a return on spend has no
        meaning for search volume.
    **kwargs : further settings for the outcome model (carryover, saturation,
        roas priors, lift tests, seed and so on).
    """

    def __init__(self, data: pd.DataFrame, target: str, media: list[str], date_col: str, mediator: str,
                 mediator_media: list[str] | None = None, controls: list[str] | None = None,
                 mediator_controls: list[str] | None = None, mediator_kwargs: dict | None = None, **kwargs) -> None:
        media = list(media)
        mediator_media = list(media if mediator_media is None else mediator_media)
        unknown = set(mediator_media) - set(media)
        if unknown:
            raise ValueError(f"mediator_media must also be in media: {sorted(unknown)}")
        if not mediator_media:
            raise ValueError("at least one channel must drive the mediator")
        if mediator in media:
            raise ValueError("the mediator is not a paid channel; give its column as mediator only")
        if mediator not in data.columns:
            raise ValueError(f"mediator column {mediator!r} is not in the data")
        controls = [c for c in (controls or []) if c != mediator]
        self.target, self.media, self.date_col = target, media, date_col
        self.mediator, self.mediator_media = mediator, mediator_media
        mk = {"roas_prior_scale": None, "seed": kwargs.get("seed", 0)} | dict(mediator_kwargs or {})
        self.mediator_model = MMM(data, target=mediator, media=mediator_media, date_col=date_col,
                                  controls=list(mediator_controls or []), **mk)
        self.outcome_model = MMM(data, target=target, media=media, date_col=date_col,
                                 controls=controls + [mediator], **kwargs)
        self.seed = int(kwargs.get("seed", 0))
        self._cache = None

    # ------------------------------------------------------------- fitting
    def fit(self, **fit_kwargs) -> "MediatedMMM":
        """Fit both models (``fit_kwargs`` go to :meth:`papilon.MMM.fit`)."""
        self.mediator_model.fit(**fit_kwargs)
        self.outcome_model.fit(**fit_kwargs)
        self._cache = None
        return self

    @property
    def gate_results(self) -> dict:
        """The sampling gate's verdict for each of the two models."""
        return {"mediator": next(iter(self.mediator_model.gate_results.values()), None),
                "outcome": next(iter(self.outcome_model.gate_results.values()), None)}

    def _require_fit(self) -> None:
        if self.mediator_model._draws is None or self.outcome_model._draws is None:
            raise RuntimeError("call fit() first")

    def _mediator_coef_draws(self) -> np.ndarray:
        """Effect on the outcome of one unit of the mediator, per outcome-model draw (target units).

        The outcome model integrates its baseline coefficients out; here they are
        drawn from their exact conditional posterior (normal given the noise
        variance, inverse gamma for the variance), so the coefficient's uncertainty
        is kept.
        """
        m = self.outcome_model
        eff = m._effects(m._draws)
        mn, bn = m._marginal_parts(m.y[:, None] - eff.sum(axis=2))
        rng = np.random.default_rng(self.seed + 7)
        n = mn.shape[1]
        sigma2 = bn / rng.gamma(m._an, 1.0, size=n)
        L = np.linalg.cholesky(m._vn + 1e-12 * np.eye(len(m._vn)))
        coef = mn + (L @ rng.standard_normal((len(m._vn), n))) * np.sqrt(sigma2)[None, :]
        i = m._base_x.shape[1] - len(m.controls) + m.controls.index(self.mediator)
        sd = m._ctrl_stats[m.controls.index(self.mediator)][1]
        return coef[i] / sd * m.y_scale

    def effect_draws(self) -> dict:
        """Posterior draws, shape (draws, channels in ``media``), of each channel's contribution.

        ``direct`` is the outcome model's contribution; ``mediator_change`` is the
        total change the channel made in the mediator over the window (zero for
        channels that do not drive it); ``indirect`` is the change in the outcome
        that follows from it; ``total`` is their sum. Draws of the two models are
        paired by index.
        """
        self._require_fit()
        if self._cache is not None:
            return self._cache
        mo, mm = self.outcome_model, self.mediator_model
        direct = mo._effects(mo._draws)[:, :, :len(self.media)].sum(axis=0) * mo.y_scale
        n = direct.shape[0]
        dmed = np.zeros_like(direct)
        med_eff = mm._effects(mm._draws)[:, :, :len(self.mediator_media)].sum(axis=0) * mm.y_scale
        idx = np.random.default_rng(self.seed + 11).permutation(med_eff.shape[0])[:n]
        for k, c in enumerate(self.mediator_media):
            dmed[:, self.media.index(c)] = med_eff[idx, k]
        coef = self._mediator_coef_draws()
        indirect = dmed * coef[:, None]
        self._cache = {"direct": direct, "indirect": indirect, "total": direct + indirect,
                       "mediator_change": dmed, "mediator_coef": coef}
        return self._cache

    # ------------------------------------------------------------ reading
    def effects(self) -> pd.DataFrame:
        """Each channel's direct, indirect and total contribution over the window, with 90% intervals.

        ``single_equation`` is what one model with the mediator as a control reports
        for the channel (its direct effect alone); ``share_indirect`` is the part of
        the total that runs through the mediator.
        """
        d = self.effect_draws()
        q = lambda x, p: np.quantile(x, p, axis=0)
        tot = d["total"]
        with np.errstate(all="ignore"):
            share = np.where(tot.mean(0) != 0, d["indirect"].mean(0) / tot.mean(0), 0.0)
        return pd.DataFrame({
            "direct": d["direct"].mean(0), "indirect": d["indirect"].mean(0),
            "total": tot.mean(0), "total_p05": q(tot, 0.05), "total_p95": q(tot, 0.95),
            "share_indirect": share, "mediator_change": d["mediator_change"].mean(0),
            "single_equation": d["direct"].mean(0),
        }, index=pd.Index(self.media, name="channel"))

    def get_roi(self) -> pd.DataFrame:
        """Return on spend per paid channel counting both paths, with a 90% interval and the direct-only return."""
        d = self.effect_draws()
        spend = self.outcome_model._spend_tot
        r = d["total"] / spend
        return pd.DataFrame({"spend": spend, "roas_mean": r.mean(0),
                             "roas_p05": np.quantile(r, 0.05, axis=0), "roas_p95": np.quantile(r, 0.95, axis=0),
                             "direct_roas": (d["direct"] / spend).mean(0),
                             "indirect_roas": (d["indirect"] / spend).mean(0)},
                            index=pd.Index(self.media, name="channel"))

    def mediator_effect(self) -> dict:
        """Posterior mean and 90% interval of the outcome change per unit of the mediator."""
        c = self.effect_draws()["mediator_coef"]
        return {"mean": float(c.mean()), "p05": float(np.quantile(c, 0.05)), "p95": float(np.quantile(c, 0.95))}

    def summary(self) -> str:
        """Plain sentences: how much of each mediated channel's effect the single-equation model misses."""
        e = self.effects()
        lines = []
        for c in self.mediator_media:
            r = e.loc[c]
            lines.append(f"{c}: total {r.total:,.0f} (90% {r.total_p05:,.0f} to {r.total_p95:,.0f}); "
                         f"{r.share_indirect:.0%} runs through {self.mediator}. A single model with "
                         f"{self.mediator} as a control reports {r.single_equation:,.0f}.")
        return "\n".join(lines)
