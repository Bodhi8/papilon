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
"""Customer lifetime value: how often customers buy, how long they stay and what they spend.

``BGNBD`` and ``ParetoNBD`` cover buying without a contract (retail, travel),
``ShiftedBetaGeometric`` covers subscriptions, and ``GammaGamma`` covers spend per order.
Models are fitted by maximum posterior with a weak prior; ranges come from a normal
approximation on the log parameters, which suits the thousands of customers these
models are used on.

References: Fader, Hardie and Lee (2005), "Counting your customers the easy way";
Schmittlein, Morrison and Colombo (1987); Fader and Hardie (2007), "How to project customer
retention"; Fader and Hardie (2013), "The Gamma-Gamma model of monetary value".
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import betaln, gammaln, hyp2f1

__all__ = ["rfm_summary", "rfm_segments", "BGNBD", "ParetoNBD", "GammaGamma", "ShiftedBetaGeometric", "customer_lifetime_value"]


def rfm_summary(orders: pd.DataFrame, customer_col: str, date_col: str, value_col: str | None = None, period: str = "W",
                end=None) -> pd.DataFrame:
    """Per customer: ``frequency`` (repeat purchase periods), ``recency`` (age at the last one),
    ``T`` (age now) and ``value`` (average spend per repeat purchase period).

    Ages are in units of ``period``: "D", "W" or "M" (30.4375 days). Orders on the same day count once.
    """
    days = {"D": 1.0, "W": 7.0, "M": 30.4375}
    if period not in days:
        raise ValueError('period must be "D", "W" or "M"')
    o = orders.copy()
    o[date_col] = pd.to_datetime(o[date_col]).dt.normalize()
    end = o[date_col].max() if end is None else pd.Timestamp(end)
    o = o[o[date_col] <= end]
    o["_v"] = o[value_col].astype(float) if value_col else 0.0
    d = o.groupby([customer_col, date_col], as_index=False)["_v"].sum()
    first = d.groupby(customer_col)[date_col].transform("min")
    rep = d[d[date_col] > first]
    g = d.groupby(customer_col)[date_col]
    out = pd.DataFrame({"frequency": g.size() - 1, "recency": (g.max() - g.min()).dt.days / days[period],
                        "T": (end - g.min()).dt.days / days[period]})
    if value_col:
        out["value"] = rep.groupby(customer_col)["_v"].mean().reindex(out.index).fillna(0.0)
    return out


def rfm_segments(rfm: pd.DataFrame, bins: int = 4) -> pd.DataFrame:
    """Add quantile scores for recency, frequency and value (``bins`` is best) and a segment name."""
    def score(v):
        return np.ceil(v.rank(method="average", pct=True) * bins).clip(1, bins).astype(int)
    out = rfm.copy()
    out["r"], out["f"] = score(-(rfm["T"] - rfm["recency"])), score(rfm["frequency"])
    if "value" in rfm:
        out["m"] = score(rfm["value"])
    hi, once = (bins + 1) // 2 + 1, rfm["frequency"] == 0
    names = np.select([once, (out.r >= hi) & (out.f >= hi), (out.r < hi) & (out.f >= hi), out.r >= hi],
                      ["one-time", "best", "slipping", "recent"], "dormant")
    out["segment"] = names
    return out


class _Fitted:
    """Maximum posterior fit on log parameters, with a normal approximation for ranges."""

    names: tuple = ()
    _prior_sd = 3.0

    def __init__(self) -> None:
        self.params, self._mode, self._cov = {}, None, None

    def _maximize(self, loglik, starts):
        def f(z):
            with np.errstate(all="ignore"):
                v = -loglik(np.exp(z)) + 0.5 * np.sum((z / self._prior_sd) ** 2)
            return v if np.isfinite(v) else 1e12
        best = min((minimize(f, np.log(s), method="Nelder-Mead", options={"maxiter": 4000, "maxfev": 4000, "xatol": 1e-6, "fatol": 1e-7})
                    for s in starts), key=lambda r: r.fun)
        z, k, h = best.x, len(best.x), 1e-3
        H = np.empty((k, k))
        E = np.eye(k) * h
        for a in range(k):
            for b in range(a, k):
                H[a, b] = H[b, a] = (f(z + E[a] + E[b]) - f(z + E[a] - E[b]) - f(z - E[a] + E[b]) + f(z - E[a] - E[b])) / (4 * h * h)
        val, vec = np.linalg.eigh(H)
        self._mode, self._cov = z, (vec / np.maximum(val, 1 / self._prior_sd ** 2)) @ vec.T
        self.params = dict(zip(self.names, np.exp(z)))
        return self

    def _p(self, params=None):
        if self._mode is None:
            raise RuntimeError("call fit() first")
        return list(self.params.values()) if params is None else params

    def draws(self, n: int = 200, seed: int = 0) -> np.ndarray:
        """Approximate posterior draws of the parameters, shape (n, parameters)."""
        self._p()
        return np.exp(np.random.default_rng(seed).multivariate_normal(self._mode, self._cov, n))

    def summary(self) -> pd.DataFrame:
        d = self.draws(4000)
        return pd.DataFrame({"estimate": list(self.params.values()), "p05": np.quantile(d, 0.05, axis=0), "p95": np.quantile(d, 0.95, axis=0)},
                            index=pd.Index(self.names, name="parameter"))


def _rfm(rfm):
    x, tx, T = (rfm[c].to_numpy(dtype=float) for c in ("frequency", "recency", "T"))
    if np.any(tx > T + 1e-9) or np.any(x < 0):
        raise ValueError("need 0 <= recency <= T and frequency >= 0; see papilon.customers.rfm_summary")
    return x, tx, T


class _Buying(_Fitted):
    def total_purchases(self, rfm: pd.DataFrame, periods: float, n: int = 100) -> dict:
        """Expected repeat purchases by all these customers over the next ``periods``.

        The 90% range is for the expected total: it covers what the data leaves open about
        the parameters, not the luck of which customers happen to buy.
        """
        d = [float(np.sum(self.expected_purchases(rfm, periods, params=p))) for p in self.draws(n)]
        return {"mean": float(np.sum(self.expected_purchases(rfm, periods))), "p05": float(np.quantile(d, 0.05)), "p95": float(np.quantile(d, 0.95))}


class BGNBD(_Buying):
    """Buying without a contract: customers buy at their own rate and may stop after any purchase."""

    names = ("r", "alpha", "a", "b")

    def fit(self, rfm: pd.DataFrame) -> "BGNBD":
        x, tx, T = _rfm(rfm)

        def ll(p):
            r, al, a, b = p
            head = gammaln(r + x) - gammaln(r) + r * np.log(al) + betaln(a, b + x) - betaln(a, b)
            alive = -(r + x) * np.log(al + T)
            gone = np.where(x > 0, np.log(a) - np.log(b + np.maximum(x, 1) - 1) - (r + x) * np.log(al + tx), -np.inf)
            return float(np.sum(head + np.logaddexp(alive, gone)))
        s = max(float(np.median(T)), 1.0)
        return self._maximize(ll, [(0.5, 0.2 * s, 0.5, 2.0), (1.5, 0.05 * s, 1.0, 5.0)])

    def _odds_gone(self, p, x, tx, T):
        r, al, a, b = p
        return np.where(x > 0, a / (b + np.maximum(x, 1) - 1) * np.exp((r + x) * (np.log(al + T) - np.log(al + tx))), 0.0)

    def probability_alive(self, rfm: pd.DataFrame, params=None) -> np.ndarray:
        return 1 / (1 + self._odds_gone(self._p(params), *_rfm(rfm)))

    def expected_purchases(self, rfm: pd.DataFrame, periods: float, params=None) -> np.ndarray:
        """Expected repeat purchases per customer over the next ``periods``."""
        x, tx, T = _rfm(rfm)
        r, al, a, b = self._p(params)
        a = a + 1e-6 if abs(a - 1) < 1e-6 else a
        z = periods / (al + T + periods)
        grow = 1 - np.exp((r + x) * (np.log(al + T) - np.log(al + T + periods))) * hyp2f1(r + x, b + x, a + b + x - 1, z)
        return (a + b + x - 1) / (a - 1) * grow / (1 + self._odds_gone((r, al, a, b), x, tx, T))


class ParetoNBD(_Buying):
    """Buying without a contract: customers buy at their own rate and may stop at any moment."""

    names = ("r", "alpha", "s", "beta")

    @staticmethod
    def _a0(p, x, tx, T):
        r, al, s, be = p
        k = r + s + x
        big, second, gap = (al, s + 1, al - be) if al >= be else (be, r + x, be - al)
        # scaled by (al + T)^(r + x) (be + T)^s to stay in range
        scale = (r + x) * np.log(al + T) + s * np.log(be + T)
        f = lambda t: hyp2f1(k, second, k + 1, gap / (big + t)) * np.exp(scale - k * np.log(big + t))
        return np.maximum(f(tx) - f(T), 0.0)

    def fit(self, rfm: pd.DataFrame) -> "ParetoNBD":
        x, tx, T = _rfm(rfm)

        def ll(p):
            r, al, s, be = p
            head = gammaln(r + x) - gammaln(r) + r * np.log(al) - (r + x) * np.log(al + T) + s * (np.log(be) - np.log(be + T))
            return float(np.sum(head + np.log1p(s / (r + s + x) * self._a0(p, x, tx, T))))
        t = max(float(np.median(T)), 1.0)
        return self._maximize(ll, [(0.5, 0.2 * t, 0.5, 0.3 * t), (1.0, 0.1 * t, 0.8, 0.8 * t)])

    def probability_alive(self, rfm: pd.DataFrame, params=None) -> np.ndarray:
        x, tx, T = _rfm(rfm)
        p = self._p(params)
        return 1 / (1 + p[2] / (p[0] + p[2] + x) * self._a0(p, x, tx, T))

    def expected_purchases(self, rfm: pd.DataFrame, periods: float, params=None) -> np.ndarray:
        """Expected repeat purchases per customer over the next ``periods``."""
        x, tx, T = _rfm(rfm)
        r, al, s, be = self._p(params)
        s1 = s - 1 if abs(s - 1) > 1e-6 else 1e-6
        life = (be + T) / s1 * (1 - ((be + T) / (be + T + periods)) ** s1)          # expected active time if active now
        return self.probability_alive(rfm, (r, al, s, be)) * (r + x) / (al + T) * life


class GammaGamma(_Fitted):
    """Average spend per purchase, pulled toward the overall average for customers with few purchases.

    Assumes spend per purchase is unrelated to how often a customer buys; check the correlation first.
    """

    names = ("p", "q", "gamma")

    def fit(self, rfm: pd.DataFrame) -> "GammaGamma":
        d = rfm[(rfm["frequency"] > 0) & (rfm["value"] > 0)]
        if len(d) < 10:
            raise ValueError("need at least 10 customers with a repeat purchase")
        x, self._scale = d["frequency"].to_numpy(float), float(d["value"].mean())
        m = d["value"].to_numpy(float) / self._scale

        def ll(v):
            p, q, g = v
            return float(np.sum(gammaln(p * x + q) - gammaln(p * x) - gammaln(q) + q * np.log(g) + (p * x - 1) * np.log(m)
                                + p * x * np.log(x) - (p * x + q) * np.log(g + m * x)))
        self._maximize(ll, [(2.0, 3.0, 1.0), (6.0, 4.0, 0.5)])
        self.params["gamma"] *= self._scale
        self._mode = self._mode + np.array([0, 0, np.log(self._scale)])
        return self

    def expected_value(self, rfm: pd.DataFrame, params=None) -> np.ndarray:
        """Expected spend per purchase for each customer."""
        p, q, g = self._p(params)
        x, m = rfm["frequency"].to_numpy(float), rfm["value"].to_numpy(float)
        if q <= 1:
            raise ValueError("spend is too spread out for a finite average (q is 1 or less)")
        return p * (g + m * x) / (p * x + q - 1)


class ShiftedBetaGeometric(_Fitted):
    """Subscriptions: each customer renews with a fixed chance that differs between customers.

    ``fit`` takes customers still active at each renewal, starting with the number
    acquired: ``[1000, 869, 743, 653]``, or a dict of such lists by cohort.
    """

    names = ("alpha", "beta")

    def fit(self, active) -> "ShiftedBetaGeometric":
        cohorts = [np.asarray(v, dtype=float) for v in (active.values() if isinstance(active, dict) else [active])]
        for v in cohorts:
            if len(v) < 2 or np.any(np.diff(v) > 0) or np.any(v < 0):
                raise ValueError("active customers must be a non-increasing series of at least two counts")

        def ll(p):
            tot = 0.0
            for v in cohorts:
                s = self._survival(p, len(v))
                tot += np.sum(-np.diff(v) * np.log(np.maximum(s[:-1] - s[1:], 1e-300))) + v[-1] * np.log(s[-1])
            return float(tot)
        return self._maximize(ll, [(1.0, 3.0), (0.5, 1.0)])

    @staticmethod
    def _survival(p, n):
        t = np.arange(1, n)
        return np.concatenate([[1.0], np.cumprod((p[1] + t - 1) / (p[0] + p[1] + t - 1))])

    def survival(self, periods: int) -> pd.DataFrame:
        """Share still active after 0 to ``periods`` renewals, with a 90% range, and the retention rate at each."""
        s = self._survival(self._p(), periods + 1)
        d = np.array([self._survival(p, periods + 1) for p in self.draws(500)])
        return pd.DataFrame({"renewal": np.arange(periods + 1), "active": s, "p05": np.quantile(d, 0.05, axis=0), "p95": np.quantile(d, 0.95, axis=0),
                             "retention": np.concatenate([[np.nan], s[1:] / s[:-1]])})

    def lifetime_value(self, margin: float, discount: float = 0.0, periods: int = 120, renewals: int = 0) -> float:
        """Discounted margin from a customer over ``periods``, counted from the next payment, given ``renewals`` so far."""
        s = self._survival(self._p(), renewals + periods + 1)
        after = s[renewals + 1:] / s[renewals] if renewals else s[:-1]
        return float(margin * np.sum(after / (1 + discount) ** np.arange(periods)))


def customer_lifetime_value(buying, rfm: pd.DataFrame, periods: int = 52, spend: GammaGamma | None = None, margin: float = 1.0,
                            discount: float = 0.0) -> pd.DataFrame:
    """Expected future value per customer over the next ``periods``.

    ``buying`` is a fitted :class:`BGNBD` or :class:`ParetoNBD`. Without ``spend``, each customer's own
    average is used, which is noisy for customers with few purchases. ``discount`` is per period.
    """
    value = rfm["value"].to_numpy(float) if spend is None else spend.expected_value(rfm)
    steps = np.unique(np.linspace(0, periods, min(periods, 26) + 1))
    cum = np.stack([np.zeros(len(rfm)) if t == 0 else buying.expected_purchases(rfm, t) for t in steps], axis=1)
    disc = (1 + discount) ** -((steps[1:] + steps[:-1]) / 2)
    return pd.DataFrame({"probability_alive": buying.probability_alive(rfm), "expected_purchases": cum[:, -1], "value_per_purchase": value,
                         "lifetime_value": margin * value * (np.diff(cum, axis=1) @ disc)}, index=rfm.index)
