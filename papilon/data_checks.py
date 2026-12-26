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
"""Checks to run on marketing data before fitting a model."""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["check_data"]


def check_data(data: pd.DataFrame, target: str, media: list[str], date_col: str, controls: list[str] | None = None,
               geo_col: str | None = None, volume: dict | None = None) -> pd.DataFrame:
    """Look for the data problems that most often spoil a marketing mix model.

    Returns one row per check and column with ``status`` ("ok", "look" or "fix"), the
    number behind it and what it means. ``volume`` optionally maps a paid channel to its
    impressions or clicks column, to check spend against delivery and cost per unit.
    With ``geo_col``, region averages are removed before checking how channels move together.
    """
    controls, rows = list(controls or []), []
    df = data.copy()
    df[date_col] = pd.to_datetime(df[date_col])

    def add(check, column, status, value, detail):
        rows.append({"check": check, "column": column, "status": status, "value": value, "detail": detail})

    groups = [("", df)] if geo_col is None else list(df.groupby(geo_col))
    dup = sum(int(g[date_col].duplicated().sum()) for _, g in groups)
    add("duplicate periods", date_col, "fix" if dup else "ok", dup, "each period should appear once" + (" per region" if geo_col else ""))
    gaps = 0
    for _, g in groups:
        d = g[date_col].drop_duplicates().sort_values()
        step = d.diff().dropna().dt.days
        if len(step):
            med = step.median()
            gaps += int((step > (1.15 * med if med > 1 else 1)).sum())
    add("missing periods", date_col, "fix" if gaps else "ok", gaps, "gaps in the calendar break carryover")
    cols = [target, *media, *controls]
    for c in cols:
        v = pd.to_numeric(df[c], errors="coerce")
        bad = int(v.isna().sum())
        if bad:
            add("missing values", c, "fix", bad, "fill or explain them before fitting")
        if c in media and (v < 0).any():
            add("negative values", c, "fix", int((v < 0).sum()), "spend cannot be negative; look for refunds or credits")
    T = df[date_col].nunique()
    params = 5 + 3 * len(media) + len(controls)
    per = len(df) / params
    add("rows per parameter", "all", "ok" if per >= 7 else "look", round(per, 1),
        f"{len(df)} rows for about {params} parameters; under 7, ranges will lean on the priors")
    X = df[[*media, *controls]].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.mean())
    if geo_col is not None:
        X = X - X.groupby(df[geo_col].to_numpy()).transform("mean")
    Z = (X - X.mean()) / X.std().replace(0, np.nan)
    live = [c for c in Z.columns if Z[c].notna().all()]
    for c in media:
        if c not in live:
            add("variation", c, "fix", 0.0, "spend never changes, so its effect cannot be told from the baseline")
            continue
        g = pd.to_numeric(df[c], errors="coerce")
        cv = float(g.groupby(df[geo_col]).std().mean() / max(g.mean(), 1e-12)) if geo_col else float(g.std() / max(g.mean(), 1e-12))
        add("variation", c, "look" if cv < 0.15 else "ok", round(cv, 2),
            "spend barely moves; plan a test" if cv < 0.15 else "standard deviation of spend over its average")
        others = [o for o in live if o != c]
        if others:
            coef, *_ = np.linalg.lstsq(Z[others].to_numpy(), Z[c].to_numpy(), rcond=None)
            r2 = 1 - np.sum((Z[c].to_numpy() - Z[others].to_numpy() @ coef) ** 2) / np.sum(Z[c].to_numpy() ** 2)
            vif = float(1 / max(1 - r2, 1e-6))
            add("moves with other inputs (VIF)", c, "fix" if vif > 10 else "look" if vif > 5 else "ok", round(vif, 1),
                "hard to separate from the others without a lift test" if vif > 5 else "separable from the other inputs")
        zero = float((g == 0).mean())
        if zero > 0.8:
            add("mostly dark", c, "look", round(zero, 2), "spend is zero in most rows; expect a wide range")
        share = float(g.sum() / max(sum(pd.to_numeric(df[m], errors="coerce").sum() for m in media), 1e-12))
        if share < 0.01:
            add("tiny channel", c, "look", round(share, 4), "under 1% of spend; consider combining it with a similar channel")
    y = pd.to_numeric(df.groupby(date_col)[target].sum())
    r = y - y.rolling(9, center=True, min_periods=3).median()
    s = 1.4826 * float((r - r.median()).abs().median())
    out = r.index[(r - r.median()).abs() > 6 * s] if s > 0 else []
    add("unusual periods", target, "look" if len(out) else "ok", len(out),
        ("explain with an event: " + ", ".join(str(d.date()) for d in list(out)[:6])) if len(out) else "no period stands far from its neighbours")
    for c, vol in dict(volume or {}).items():
        sp, vv = pd.to_numeric(df[c], errors="coerce"), pd.to_numeric(df[vol], errors="coerce")
        off = int(((sp > 0) ^ (vv > 0)).sum())
        add("spend without delivery", c, "fix" if off else "ok", off, f"rows where only one of {c} and {vol} is above zero")
        cpu = (sp / vv.where(vv > 0)).replace([np.inf], np.nan).dropna()
        if len(cpu) > 10:
            q1, q3 = cpu.quantile([0.25, 0.75])
            odd = int(((cpu > q3 + 3 * (q3 - q1)) | (cpu < q1 - 3 * (q3 - q1))).sum())
            add("cost per unit", c, "look" if odd else "ok", odd, "rows with an unusual cost per unit")
    if T < 104:
        add("history", date_col, "look", T, "yearly seasonality is hard to learn from under two years of weekly data")
    order = {"fix": 0, "look": 1, "ok": 2}
    return pd.DataFrame(rows).sort_values("status", key=lambda s: s.map(order), kind="stable").reset_index(drop=True)
