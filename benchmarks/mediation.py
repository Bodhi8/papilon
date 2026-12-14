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
"""MediatedMMM on simulated brands where part of TV's effect runs through branded search.

    python benchmarks/mediation.py [n_worlds]

For each world (seeds 0 to n_worlds - 1 of ``make_synthetic_mediated_mmm``) it fits
the two-equation model and a single model without search volume, and reports how
often the 90% interval for TV's total effect holds the truth, how far the
single-equation answer (search volume as a control) falls short, and what paid
search's return looks like with and without search volume in the model.
"""

import sys
import warnings

import numpy as np
import pandas as pd

from papilon import MMM, MediatedMMM, make_synthetic_mediated_mmm

MEDIA = ["tv", "paid_social", "paid_search"]


def run(n_worlds: int = 20) -> pd.DataFrame:
    rows = []
    for seed in range(n_worlds):
        df, truth = make_synthetic_mediated_mmm(seed=seed)
        s = truth["summary"]
        m = MediatedMMM(df, "sales", MEDIA, "date", mediator="branded_search", mediator_media=["tv"], seed=seed).fit()
        e, d = m.effects().loc["tv"], m.effect_draws()
        dq = d["mediator_change"][:, 0]
        without = MMM(df, "sales", MEDIA, "date", seed=seed).fit().get_roi().loc["paid_search", "roas_mean"]
        rows.append({"seed": seed, "true_total": s["tv"]["contribution_total"], "total": e.total,
                     "p05": e.total_p05, "p95": e.total_p95, "single_equation": e.single_equation,
                     "true_search_from_tv": s["tv"]["search_volume_from_tv"], "search_from_tv": dq.mean(),
                     "search_p05": np.quantile(dq, 0.05), "search_p95": np.quantile(dq, 0.95),
                     "search_effect": d["mediator_coef"].mean(),
                     "paid_search_roas_true": s["paid_search"]["roas"],
                     "paid_search_roas_with_control": m.get_roi().loc["paid_search", "roas_mean"],
                     "paid_search_roas_without": without})
    return pd.DataFrame(rows)


def summarize(r: pd.DataFrame) -> dict:
    return {
        "worlds": len(r),
        "total_interval_holds_truth": float(((r.p05 <= r.true_total) & (r.true_total <= r.p95)).mean()),
        "total_over_truth": float((r.total / r.true_total).mean()),
        "single_equation_over_truth": float((r.single_equation / r.true_total).mean()),
        "search_lift_interval_holds_truth": float(((r.search_p05 <= r.true_search_from_tv)
                                                   & (r.true_search_from_tv <= r.search_p95)).mean()),
        "search_lift_over_truth": float((r.search_from_tv / r.true_search_from_tv).mean()),
        "search_effect_mean": float(r.search_effect.mean()),
        "paid_search_roas_true": float(r.paid_search_roas_true.mean()),
        "paid_search_roas_with_control": float(r.paid_search_roas_with_control.mean()),
        "paid_search_roas_without": float(r.paid_search_roas_without.mean()),
    }


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    res = run(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
    for k, v in summarize(res).items():
        print(f"{k:36s} {v:.3f}" if isinstance(v, float) else f"{k:36s} {v}")
