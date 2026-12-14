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
"""MediatedMMM against a simulated brand where TV works partly through branded search."""

import numpy as np
import pandas as pd
import pytest

from papilon import MarketingGraph, MediatedMMM, MMM, make_synthetic_mediated_mmm

MEDIA = ["tv", "paid_social", "paid_search"]


def fit(seed=2026):
    df, truth = make_synthetic_mediated_mmm(seed=seed)
    m = MediatedMMM(df, "sales", MEDIA, "date", mediator="branded_search", mediator_media=["tv"], seed=seed).fit()
    return df, truth, m


def test_simulator_truth_adds_up():
    df, truth = make_synthetic_mediated_mmm()
    tv = truth["summary"]["tv"]
    assert tv["contribution_total"] == pytest.approx(tv["direct"] + tv["indirect"])
    assert 0.4 < tv["share_indirect"] < 0.55
    assert list(df.columns) == ["date", "tv", "paid_social", "paid_search", "branded_search", "sales"]


def test_total_effect_recovered_and_single_equation_understates():
    _, truth, m = fit()
    e = m.effects()
    tv, true = e.loc["tv"], truth["summary"]["tv"]["contribution_total"]
    assert tv.total_p05 <= true <= tv.total_p95
    assert tv.single_equation < 0.8 * tv.total
    assert 0.25 < tv.share_indirect < 0.7
    assert (e.loc[["paid_social", "paid_search"], "indirect"] == 0).all()
    assert m.gate_results["outcome"].passed and m.gate_results["mediator"].passed
    roi = m.get_roi()
    assert roi.loc["tv", "roas_mean"] == pytest.approx(roi.loc["tv", "direct_roas"] + roi.loc["tv", "indirect_roas"])
    assert "runs through branded_search" in m.summary()


def test_coverage_across_worlds():
    hits, ratio_total, ratio_single = 0, [], []
    for seed in range(8):
        _, truth, m = fit(seed)
        e, true = m.effects().loc["tv"], truth["summary"]["tv"]["contribution_total"]
        hits += e.total_p05 <= true <= e.total_p95
        ratio_total.append(e.total / true)
        ratio_single.append(e.single_equation / true)
    assert hits >= 6
    assert 0.85 < np.mean(ratio_total) < 1.3
    assert np.mean(ratio_single) < 0.8


def test_leaving_the_mediator_out_overstates_paid_search():
    df, truth, m = fit()
    without = MMM(df, "sales", MEDIA, "date").fit().get_roi().loc["paid_search", "roas_mean"]
    assert without > m.get_roi().loc["paid_search", "roas_mean"] > 0
    assert without > 1.5 * truth["summary"]["paid_search"]["roas"]


def test_input_checks():
    df, _ = make_synthetic_mediated_mmm(n_weeks=60)
    with pytest.raises(ValueError):
        MediatedMMM(df, "sales", MEDIA, "date", mediator="branded_search", mediator_media=["radio"])
    with pytest.raises(ValueError):
        MediatedMMM(df, "sales", MEDIA + ["branded_search"], "date", mediator="branded_search")
    with pytest.raises(ValueError):
        MediatedMMM(df, "sales", MEDIA, "date", mediator="brand_queries")
    with pytest.raises(ValueError):
        MediatedMMM(df, "sales", MEDIA, "date", mediator="branded_search", mediator_media=[])
    m = MediatedMMM(df, "sales", MEDIA, "date", mediator="branded_search", controls=["branded_search"])
    assert m.outcome_model.controls == ["branded_search"]
    with pytest.raises(RuntimeError):
        m.effects()


def graph(column="branded_search"):
    return (MarketingGraph("sales").channel("tv", stage="upper").channel("paid_social", stage="mid")
            .channel("paid_search").mediator("branded_search", sources=["tv"], column=column, confounds=["paid_search"]))


def test_graph_audit_kwargs_and_build():
    df, truth = make_synthetic_mediated_mmm()
    g = graph()
    a = g.audit(df)
    assert list(a.loc[a.issue == "blocked_mediator", "subject"]) == ["tv"]
    assert g.model_kwargs()["controls"] == ["branded_search"]
    kw = g.mediated_kwargs(df)
    assert kw["mediator"] == "branded_search" and kw["mediator_media"] == ["tv"] and kw["controls"] == []
    ident = g.identification().set_index("channel")
    assert ident.loc["paid_search", "adjust_for"] == "branded_search"
    assert "Mediator branded_search (column branded_search), raised by tv" in g.describe()
    m = g.build_mediated_model(df, "date").fit()
    assert m.effects().loc["tv", "share_indirect"] > 0.2
    back = MarketingGraph.from_dict(g.to_dict())
    assert back._is_mediator("branded_search")


def test_graph_without_mediator_data():
    g = graph(column=None)
    a = g.audit()
    assert set(a.issue) == {"unobserved_confounder", "unmeasured_mediator"}
    with pytest.raises(ValueError):
        g.mediated_kwargs()
    g2 = MarketingGraph("sales").channel("tv").driver("price", ["sales"], column="price")
    with pytest.raises(ValueError):
        g2.mediates("tv", "price")
