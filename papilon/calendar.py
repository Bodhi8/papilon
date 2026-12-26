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
"""Holiday dates for the ``events`` argument of :class:`papilon.MMM` and :class:`papilon.GeoMMM`."""
from __future__ import annotations

import datetime as dt

import pandas as pd

__all__ = ["holidays"]


def _nth(year, month, weekday, n):
    """n-th weekday (Monday 0) of a month; n = -1 is the last."""
    if n > 0:
        first = dt.date(year, month, 1)
        return first + dt.timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))
    last = dt.date(year + month // 12, month % 12 + 1, 1) - dt.timedelta(days=1)
    return last - dt.timedelta(days=(last.weekday() - weekday) % 7)


def _easter(y):
    """Western Easter Sunday (the anonymous Gregorian algorithm)."""
    a, b, c = y % 19, y // 100, y % 100
    d, e = divmod(b, 4)
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    m = (32 + 2 * e + 2 * i - h - k) % 7
    n = (a + 11 * h + 22 * m) // 451
    month, day = divmod(h + m - 7 * n + 114, 31)
    return dt.date(y, month, day + 1)


def _us(y):
    thanks = _nth(y, 11, 3, 4)
    return {"new_year": dt.date(y, 1, 1), "mlk_day": _nth(y, 1, 0, 3), "valentines": dt.date(y, 2, 14),
            "presidents_day": _nth(y, 2, 0, 3), "easter": _easter(y), "mothers_day": _nth(y, 5, 6, 2),
            "memorial_day": _nth(y, 5, 0, -1), "fathers_day": _nth(y, 6, 6, 3), "independence_day": dt.date(y, 7, 4),
            "labor_day": _nth(y, 9, 0, 1), "halloween": dt.date(y, 10, 31), "thanksgiving": thanks,
            "black_friday": thanks + dt.timedelta(days=1), "cyber_monday": thanks + dt.timedelta(days=4),
            "christmas": dt.date(y, 12, 25)}


def holidays(start, end, country: str = "US", names: list[str] | None = None, before: int = 0, after: int = 0,
             subdiv: str | None = None) -> dict:
    """Holiday dates between ``start`` and ``end``, ready for ``MMM(events=...)``.

    The United States retail calendar is built in. Any other country (or a state or
    province with ``subdiv``) uses the optional ``holidays`` package. ``names`` keeps
    only those holidays: each one costs a parameter, so name the ones that matter to the
    business. ``before`` and ``after`` give the effect room in the periods around the date.

    Examples
    --------
    >>> import papilon
    >>> papilon.holidays("2025-01-01", "2026-12-31", names=["black_friday"])
    {'black_friday': {'dates': ['2025-11-28', '2026-11-27'], 'before': 0, 'after': 0}}
    """
    a, b = pd.Timestamp(start).date(), pd.Timestamp(end).date()
    found: dict[str, list] = {}
    if country.upper() == "US" and subdiv is None:
        for y in range(a.year, b.year + 1):
            for name, day in _us(y).items():
                found.setdefault(name, []).append(day)
    else:
        try:
            from holidays import country_holidays
        except ImportError as e:
            raise ImportError("holidays outside the built-in US calendar need the holidays package: pip install holidays") from e
        for day, label in sorted(country_holidays(country, subdiv=subdiv, years=range(a.year, b.year + 1)).items()):
            for one in label.split("; "):
                found.setdefault("_".join("".join(ch if ch.isalnum() else " " for ch in one.lower()).split()), []).append(day)
    if names is not None:
        unknown = set(names) - set(found)
        if unknown:
            raise ValueError(f"unknown holidays {sorted(unknown)}; known: {sorted(found)}")
        found = {n: found[n] for n in names}
    out = {n: {"dates": [str(d) for d in ds if a <= d <= b], "before": int(before), "after": int(after)} for n, ds in found.items()}
    return {n: e for n, e in out.items() if e["dates"]}
