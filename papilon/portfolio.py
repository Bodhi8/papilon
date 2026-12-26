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
"""One budget across several models: brands, markets, products or outcomes."""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["optimize_portfolio"]


def optimize_portfolio(models: dict, total: float | None = None, max_change: float | None = 0.3, margins: dict | None = None,
                       bounds: dict | None = None, points: int = 41) -> pd.DataFrame:
    """Split one per-period budget across the channels of several fitted models.

    ``models`` maps a name (a brand or market) to a fitted :class:`papilon.MMM` or
    :class:`papilon.GeoMMM`. ``total`` defaults to what they spend together now.
    ``margins`` puts outcomes on one scale: profit per unit of each model's target
    (default 1). Each channel stays within ``max_change`` of its current share of the
    budget unless ``bounds`` gives ``{(model, channel): (low, high)}``. Models are treated as
    independent: spend in one does not move the others.

    Returns one row per model and channel. ``attrs["summary"]`` has the expected gain,
    its 90% range and the chance of any gain.
    """
    from .mmm.model import MMM
    if not models:
        raise ValueError("give at least one fitted model")
    for m in models.values():
        if not isinstance(m, MMM):
            raise TypeError("models must be fitted papilon.MMM or papilon.GeoMMM objects")
        m._require_fit(); m._needs_identity("optimize_portfolio")
    margins, bounds = dict(margins or {}), dict(bounds or {})
    unknown = [k for k in bounds if k[0] not in models or k[1] not in models[k[0]].media] + [k for k in margins if k not in models]
    if unknown:
        raise ValueError(f"unknown models or channels: {unknown}")
    cells = [(name, j, c, float(m.spend_raw[:, j].mean())) for name, m in models.items() for j, c in enumerate(m.media)]
    now = sum(c[3] for c in cells)
    total = now if total is None else float(total)
    cur = np.array([c[3] for c in cells]) * total / now
    lo = np.zeros_like(cur) if max_change is None else cur * (1 - max_change)
    hi = 3 * cur if max_change is None else cur * (1 + max_change)
    for i, (name, _, c, _) in enumerate(cells):
        if (name, c) in bounds:
            lo[i], hi[i] = bounds[name, c]
    if not lo.sum() - 1e-9 <= total <= hi.sum() + 1e-9:
        raise ValueError(f"the limits allow between {lo.sum():,.0f} and {hi.sum():,.0f}, not {total:,.0f}")

    def value(i, xs):                                            # (draws, points), in margin units
        name, j, _, _ = cells[i]
        m, unit = models[name], np.eye(len(models[name].media))[cells[i][1]]
        return np.stack([m._curve(unit * x / m.spend_scale[j])[:, j] for x in xs], axis=1) * m.y_scale * margins.get(name, 1.0)
    plan, steps = lo.copy(), []
    for i in range(len(cells)):
        if hi[i] <= lo[i]:
            continue
        xs = np.linspace(lo[i], hi[i], points)
        v, a = value(i, xs).mean(axis=0), 0
        while a < points - 1:                                    # upper concave envelope
            s = (v[a + 1:] - v[a]) / (xs[a + 1:] - xs[a])
            b = a + 1 + int(np.argmax(s))
            steps.append((s[b - a - 1], xs[b] - xs[a], i)); a = b
    left = total - plan.sum()
    for _, width, i in sorted(steps, key=lambda t: -t[0]):
        take = min(width, left)
        if take <= 1e-12:
            break
        plan[i] += take; left -= take
    rng, rows, by_model = np.random.default_rng(0), [], {}
    for i, (name, _, c, _) in enumerate(cells):
        a, b = value(i, [cur[i], plan[i]]).T
        by_model[name] = by_model.get(name, 0.0) + b - a
        rows.append({"model": name, "channel": c, "current_spend": cur[i], "optimal_spend": plan[i], "change_in_spend": plan[i] - cur[i],
                     "current_contribution": a.mean(), "optimal_contribution": b.mean()})
    gain = sum(g[rng.integers(0, len(g), 4000)] for g in by_model.values())   # models are independent
    out = pd.DataFrame(rows)
    out.attrs["summary"] = {"expected_gain": float(sum(g.mean() for g in by_model.values())), "gain_p05": float(np.quantile(gain, 0.05)),
                            "gain_p95": float(np.quantile(gain, 0.95)), "prob_better": float(np.mean(gain > 0)),
                            "budget_by_model": out.groupby("model", sort=False).optimal_spend.sum().to_dict()}
    return out
