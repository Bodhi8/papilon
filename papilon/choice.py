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
"""How buyers choose between products, and how new products spread.

``ChoiceModel`` fits logit models of choice between alternatives: plain, nested (some
products compete more closely) and mixed (buyers differ in what they value).
``maxdiff_scores`` scores best-worst survey tasks. ``BassDiffusion`` fits adoption curves.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm, qmc

__all__ = ["ChoiceModel", "maxdiff_scores", "BassDiffusion"]


def _covariance(f, z, h=1e-3):
    k = len(z)
    H, E = np.empty((k, k)), np.eye(k) * h
    for a in range(k):
        for b in range(a, k):
            H[a, b] = H[b, a] = (f(z + E[a] + E[b]) - f(z + E[a] - E[b]) - f(z - E[a] + E[b]) + f(z - E[a] - E[b])) / (4 * h * h)
    val, vec = np.linalg.eigh(H)
    return (vec / np.maximum(val, 1e-4)) @ vec.T


class ChoiceModel:
    """Logit choice between alternatives, from one row per choice and alternative on offer.

    Parameters
    ----------
    data : long DataFrame. Alternatives missing from a choice were not on offer.
    choice_col : column identifying the choice occasion.
    alternative_col : column naming the alternative.
    chosen_col : 1 on the row that was picked, 0 on the others.
    features : numeric columns that move the choice (price, display, rating).
    nests : optional dict of group name to alternatives that compete closely.
    random : optional features whose value differs between buyers (normal across buyers).
    person_col : buyer identifier, when buyers make several choices (used with ``random``).
    intercepts : give each alternative its own starting appeal (default True).
    """

    def __init__(self, data: pd.DataFrame, choice_col: str, alternative_col: str, chosen_col: str, features: list[str],
                 nests: dict | None = None, random: list[str] | None = None, person_col: str | None = None,
                 intercepts: bool = True, simulations: int = 256, seed: int = 0):
        self.choice_col, self.alternative_col, self.chosen_col = choice_col, alternative_col, chosen_col
        self.features, self.random, self.person_col = list(features), list(random or []), person_col
        if set(self.random) - set(self.features):
            raise ValueError("random features must be listed in features")
        if nests and self.random:
            raise ValueError("use nests or random, not both")
        self.data = data.copy()
        self.alternatives = sorted(data[alternative_col].unique(), key=str)
        self.nests = {k: list(v) for k, v in (nests or {}).items()}
        inside = [a for v in self.nests.values() for a in v]
        if len(inside) != len(set(inside)) or set(inside) - set(self.alternatives):
            raise ValueError("each alternative can be in one nest, and must appear in the data")
        self._nest = [next((n for n, v in self.nests.items() if a in v), f"only {a}") for a in self.alternatives]
        self._nest_names = list(self.nests)
        self.scale = {f: float(data[f].std() or 1.0) for f in self.features}
        self.intercepts = bool(intercepts)
        self.names = ([f"{a} (intercept)" for a in self.alternatives[1:]] if intercepts else []) + self.features
        self._sim = norm.ppf(np.clip(qmc.Halton(max(len(self.random), 1), seed=seed).random(int(simulations)), 1e-6, 1 - 1e-6))
        self._all = self.names + [f"{f} (spread)" for f in self.random] + [f"{n} (closeness)" for n in self._nest_names]
        self._X, self._avail, choices = self._arrays(self.data)
        picked = self.data[self.data[chosen_col].astype(float) == 1]
        if len(picked) != len(choices) or picked[choice_col].nunique() != len(choices):
            raise ValueError("each choice needs exactly one chosen alternative")
        self._y = picked.set_index(choice_col)[alternative_col].reindex(choices).map({a: i for i, a in enumerate(self.alternatives)}).to_numpy()
        self._person = None
        if self.random and person_col is not None:
            self._person = pd.factorize(self.data.drop_duplicates(choice_col).set_index(choice_col)[person_col].reindex(choices))[0]
        self._mode, self._cov, self.log_likelihood = None, None, None

    def _arrays(self, df):
        """Features (choices, alternatives, columns), what was on offer, and the choice ids."""
        if df.duplicated([self.choice_col, self.alternative_col]).any():
            raise ValueError("an alternative appears twice in the same choice")
        ids = pd.Index(df[self.choice_col].unique())
        i, a = ids.get_indexer(df[self.choice_col]), pd.Index(self.alternatives).get_indexer(df[self.alternative_col])
        if (a < 0).any():
            raise ValueError("data has alternatives the model was not fitted on")
        J, off = len(self.alternatives), len(self.names) - len(self.features)
        X, avail = np.zeros((len(ids), J, len(self.names))), np.zeros((len(ids), J), bool)
        avail[i, a] = True
        for k, f in enumerate(self.features):
            X[i, a, off + k] = df[f].to_numpy(dtype=float) / self.scale[f]
        if off:
            for k in range(1, J):
                X[:, k, k - 1] = 1.0
        return X, avail, ids

    def _probs(self, z, X, avail, by_sim=False):
        k = len(self.names)
        V = X @ z[:k]
        if self.random:
            cols = [self.names.index(f) for f in self.random]
            V = V[None] + np.einsum("sr,njr->snj", self._sim * z[k:k + len(cols)], X[:, :, cols])
        V = np.where(avail, V, -np.inf)
        if self.nests:
            lam = 1 / (1 + np.exp(-z[k + len(self.random):]))
            names = list(dict.fromkeys(self._nest))
            top, inner = [], np.zeros_like(V)
            for n in names:
                m = np.array([x == n for x in self._nest])
                l = lam[self._nest_names.index(n)] if n in self._nest_names else 1.0
                s = np.where(avail[:, m], V[:, m] / l, -np.inf)
                peak = np.max(s, axis=1, keepdims=True)
                e = np.exp(s - np.where(np.isfinite(peak), peak, 0.0))
                tot = e.sum(axis=1, keepdims=True)
                inner[:, m] = e / np.maximum(tot, 1e-300)
                with np.errstate(divide="ignore"):
                    top.append(l * (np.log(tot[:, 0]) + peak[:, 0]))
            top = np.stack(top, axis=1)
            t = np.exp(top - top.max(axis=1, keepdims=True)); t /= t.sum(axis=1, keepdims=True)
            return inner * t[:, [names.index(n) for n in self._nest]]
        e = np.exp(V - V.max(axis=-1, keepdims=True))
        p = e / e.sum(axis=-1, keepdims=True)
        return p if by_sim or p.ndim == 2 else p.mean(axis=0)

    def _objective(self, z):
        n = len(self._y)
        with np.errstate(all="ignore"):
            if self.random:
                lp = np.log(np.maximum(self._probs(z, self._X, self._avail, by_sim=True)[:, np.arange(n), self._y], 1e-300))
                if self._person is not None:
                    per = np.zeros((lp.shape[0], self._person.max() + 1))
                    np.add.at(per.T, self._person, lp.T)
                    lp = per
                peak = lp.max(axis=0)
                ll = np.sum(peak + np.log(np.mean(np.exp(lp - peak), axis=0)))
            else:
                ll = np.sum(np.log(np.maximum(self._probs(z, self._X, self._avail)[np.arange(n), self._y], 1e-300)))
        return -float(ll) + 0.5 * float(np.sum((z / 5) ** 2))           # weak prior keeps separable data finite

    def fit(self) -> "ChoiceModel":
        z0 = np.zeros(len(self._all))
        z0[len(self.names):len(self.names) + len(self.random)] = 0.5
        r = minimize(self._objective, z0, method="BFGS", options={"gtol": 1e-4, "maxiter": 500})
        self._mode, self._cov = r.x, _covariance(self._objective, r.x)
        self.log_likelihood = -(r.fun - 0.5 * float(np.sum((r.x / 5) ** 2)))
        return self

    def _natural(self, z):
        z, k, m = np.array(z, dtype=float), len(self.names), len(self.random)
        for i, name in enumerate(self.names):
            if name in self.scale:
                z[..., i] = z[..., i] / self.scale[name]
        for i, f in enumerate(self.random):
            z[..., k + i] = np.abs(z[..., k + i]) / self.scale[f]
        z[..., k + m:] = 1 - 1 / (1 + np.exp(-z[..., k + m:]))
        return z

    def _need(self):
        if self._mode is None:
            raise RuntimeError("call fit() first")

    def draws(self, n: int = 1000, seed: int = 0) -> np.ndarray:
        self._need()
        return np.random.default_rng(seed).multivariate_normal(self._mode, self._cov, n)

    def summary(self) -> pd.DataFrame:
        """Estimates with 90% ranges. Closeness runs from 0 (no closer than the rest) to 1 (interchangeable)."""
        d = self._natural(self.draws(4000))
        return pd.DataFrame({"estimate": self._natural(self._mode), "p05": np.quantile(d, 0.05, axis=0), "p95": np.quantile(d, 0.95, axis=0)},
                            index=pd.Index(self._all, name="parameter"))

    def shares(self, data: pd.DataFrame | None = None, n: int = 200) -> pd.DataFrame:
        """Predicted share of each alternative over the choices in ``data`` (default: the fitted data), with a 90% range."""
        self._need()
        X, av, _ = self._arrays(self.data if data is None else data)
        d = np.array([self._probs(z, X, av).mean(axis=0) for z in self.draws(n)])
        return pd.DataFrame({"share": self._probs(self._mode, X, av).mean(axis=0), "p05": np.quantile(d, 0.05, axis=0), "p95": np.quantile(d, 0.95, axis=0)},
                            index=pd.Index(self.alternatives, name=self.alternative_col))

    def elasticities(self, feature: str, step: float = 0.01) -> pd.DataFrame:
        """Percent change in each column's share when the row's ``feature`` rises by one percent."""
        self._need()
        base = self._probs(self._mode, self._X, self._avail).mean(axis=0)
        rows = {}
        for a in self.alternatives:
            df = self.data.copy()
            m = df[self.alternative_col] == a
            df[feature] = df[feature].astype(float)
            df.loc[m, feature] *= 1 + step
            X, av, _ = self._arrays(df)
            rows[a] = (self._probs(self._mode, X, av).mean(axis=0) / base - 1) / step
        return pd.DataFrame(rows, index=self.alternatives).T.rename_axis(f"{feature} of")

    def willingness_to_pay(self, price: str) -> pd.DataFrame:
        """What one unit of each other feature is worth in units of ``price``, with a 90% range."""
        self._need()
        if price in self.random:
            raise ValueError("willingness to pay needs a price effect that is the same for all buyers")
        d, k = self._natural(self.draws(4000)), self.names.index(price)
        est = self._natural(self._mode)
        keep = [i for i, f in enumerate(self.names) if f in self.features and i != k]
        v = -d[:, keep] / d[:, [k]]
        return pd.DataFrame({"worth": -est[keep] / est[k], "p05": np.quantile(v, 0.05, axis=0), "p95": np.quantile(v, 0.95, axis=0)},
                            index=pd.Index([self.names[i] for i in keep], name="feature"))


def maxdiff_scores(data: pd.DataFrame, task_col: str, item_col: str, best_col: str, worst_col: str) -> pd.DataFrame:
    """Score items from best-worst tasks: one row per task and item shown, 1 in ``best_col`` and ``worst_col`` on the picks.

    ``share`` is the chance an item would be picked as best from the full list.
    """
    items = sorted(data[item_col].unique(), key=str)
    tasks = pd.Index(data[task_col].unique())
    i, a = tasks.get_indexer(data[task_col]), pd.Index(items).get_indexer(data[item_col])
    shown = np.zeros((len(tasks), len(items)), bool); shown[i, a] = True
    picks = {}
    for c in (best_col, worst_col):
        m = data[c].to_numpy(dtype=float) == 1
        if m.sum() != len(tasks) or len(set(i[m])) != len(tasks):
            raise ValueError(f"each task needs exactly one row with {c} = 1")
        picks[c] = np.empty(len(tasks), int); picks[c][i[m]] = a[m]
    n = np.arange(len(tasks))
    if np.any(picks[best_col] == picks[worst_col]):
        raise ValueError("an item cannot be both best and worst in a task")

    def f(z):
        u, tot = np.concatenate([[0.0], z]), 0.0
        left = shown.copy(); left[n, picks[best_col]] = False              # best first, then worst from the rest
        for s, c, on in ((1.0, best_col, shown), (-1.0, worst_col, left)):
            v = np.where(on, s * u, -np.inf)
            peak = v.max(axis=1)
            tot += np.sum(v[n, picks[c]] - peak - np.log(np.exp(v - peak[:, None]).sum(axis=1)))
        return -tot + 0.5 * np.sum((z / 5) ** 2)
    r = minimize(f, np.zeros(len(items) - 1), method="BFGS", options={"gtol": 1e-4})
    d = np.random.default_rng(0).multivariate_normal(r.x, _covariance(f, r.x), 4000)

    def share(z):
        u = np.concatenate([np.zeros(z.shape[:-1] + (1,)), z], axis=-1)
        e = np.exp(u - u.max(axis=-1, keepdims=True))
        return e / e.sum(axis=-1, keepdims=True)
    s = share(d)
    return pd.DataFrame({"share": share(r.x), "p05": np.quantile(s, 0.05, axis=0), "p95": np.quantile(s, 0.95, axis=0)},
                        index=pd.Index(items, name=item_col)).sort_values("share", ascending=False)


class BassDiffusion:
    """Adoption of a new product: some buyers act alone (``p``), others follow earlier buyers (``q``).

    ``fit`` takes new adopters per period from launch. Before sales peak the final market size
    is barely identified; ``market_prior`` (median, sd of the log) brings outside knowledge in.
    """

    names = ("market", "p", "q")

    def __init__(self) -> None:
        self._mode, self._cov, self.params, self.sales, self._sd = None, None, {}, None, None

    @staticmethod
    def _new(z, t):
        """Expected adopters in periods t = 1, 2, ..."""
        m, p, q = np.exp(z)
        F = lambda s: -np.expm1(-(p + q) * s) / (1 + q / p * np.exp(-(p + q) * s))
        return m * (F(t) - F(t - 1))

    def fit(self, sales, market_prior: tuple | None = None) -> "BassDiffusion":
        y = np.asarray(sales, dtype=float)
        if len(y) < 5 or np.any(y < 0):
            raise ValueError("need at least five periods of non-negative sales")
        t, scale = np.arange(1.0, len(y) + 1), max(y.mean(), 1e-12)
        r = np.sqrt(y / scale)                                             # noise grows with sales

        def f(z):
            with np.errstate(all="ignore"):
                e = r - np.sqrt(np.maximum(self._new(z, t), 0) / scale)
                v = 0.5 * len(y) * np.log(np.sum(e * e) + 1e-9)
            v += 0.5 * (((z[1] - np.log(0.02)) / 1.0) ** 2 + ((z[2] - np.log(0.35)) / 0.7) ** 2)
            m, sd = market_prior or (3 * y.sum(), 2.0)
            v += 0.5 * ((z[0] - np.log(m)) / sd) ** 2
            return v if np.isfinite(v) else 1e12
        starts = [np.log([k * y.sum(), p, q]) for k in (1.3, 4.0) for p, q in ((0.02, 0.35), (0.005, 0.7))]
        best = min((minimize(f, s, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-7, "fatol": 1e-9}) for s in starts), key=lambda x: x.fun)
        self._mode, self._cov, self.sales = best.x, _covariance(f, best.x), y
        self._sd = float(np.sqrt(np.sum((r - np.sqrt(self._new(best.x, t) / scale)) ** 2) / max(len(y) - 3, 1)) * np.sqrt(scale))
        self.params = dict(zip(self.names, np.exp(best.x)))
        return self

    def draws(self, n: int = 1000, seed: int = 0) -> np.ndarray:
        if self._mode is None:
            raise RuntimeError("call fit() first")
        return np.exp(np.random.default_rng(seed).multivariate_normal(self._mode, self._cov, n))

    def summary(self) -> pd.DataFrame:
        """Parameters and the peak period, with 90% ranges."""
        peak = lambda v: np.log(v[..., 2] / v[..., 1]) / (v[..., 1] + v[..., 2])
        d, e = self.draws(4000), np.exp(self._mode)
        d, e = np.column_stack([d, peak(d)]), np.append(e, peak(e))
        return pd.DataFrame({"estimate": e, "p05": np.quantile(d, 0.05, axis=0), "p95": np.quantile(d, 0.95, axis=0)},
                            index=pd.Index([*self.names, "peak_period"], name="parameter"))

    def forecast(self, periods: int, seed: int = 0) -> pd.DataFrame:
        """New adopters in the next ``periods``, with a 90% range."""
        rng, T = np.random.default_rng(seed), None
        d = np.log(self.draws(2000, seed))
        T = len(self.sales)
        t = np.arange(T + 1.0, T + periods + 1)
        paths = np.array([self._new(z, t) for z in d])
        noisy = np.maximum(np.sqrt(np.maximum(paths, 0)) + self._sd * rng.standard_normal(paths.shape), 0) ** 2
        return pd.DataFrame({"period": t.astype(int), "predicted": self._new(self._mode, t), "p05": np.quantile(noisy, 0.05, axis=0),
                             "p95": np.quantile(noisy, 0.95, axis=0)})
