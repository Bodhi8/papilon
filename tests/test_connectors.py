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
"""Google connectors, run against fakes that return each API's documented response shape.

No test calls Google. The fakes check the requests the connectors send (filters,
paging, query text) and answer in the format each API documents.
"""

from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from papilon import connectors as cx

DAYS = pd.date_range("2025-01-01", "2025-02-11")          # Wed Jan 1 to Tue Feb 11


# ------------------------------------------------------------ Search Console
class FakeSearchConsole:
    """searchanalytics().query(siteUrl, body).execute() -> {"rows": [{"keys": [date], ...}]}."""

    def __init__(self):
        self.bodies = []

    def searchanalytics(self):
        return self

    def query(self, siteUrl, body):
        self.bodies.append(body)
        branded = any(f["dimension"] == "query" for g in body.get("dimensionFilterGroups", []) for f in g["filters"])
        rows = [{"keys": [d.strftime("%Y-%m-%d")], "clicks": 10.0 if branded else 40.0,
                 "impressions": 100.0 if branded else 1000.0, "ctr": 0.1, "position": 2.0} for d in DAYS]
        page = rows[body["startRow"]: body["startRow"] + body["rowLimit"]]
        return NS(execute=lambda: {"rows": page} if page else {})


def test_search_console_branded_split_paging_and_weeks():
    svc = FakeSearchConsole()
    with pytest.warns(UserWarning):                       # dates older than 16 months
        out = cx.search_console("sc-domain:acme.com", "2025-01-01", "2025-02-11", ["Acme", "acme co."],
                                country="USA", service=svc, row_limit=10)
    filt = svc.bodies[0]["dimensionFilterGroups"][0]["filters"]
    assert filt[0] == {"dimension": "query", "operator": "includingRegex", "expression": r"(?i)(acme|acme co\.)"}
    assert filt[1] == {"dimension": "country", "operator": "equals", "expression": "usa"}
    has_query = lambda b: any(f["dimension"] == "query" for f in b["dimensionFilterGroups"][0]["filters"])
    assert sum(not has_query(b) for b in svc.bodies) == 5     # the all-queries request keeps the country filter only
    assert len(svc.bodies) == 2 * 5                       # 42 days at 10 rows a page, two requests
    # partial first week (Wed to Sun) and last week (Mon, Tue) are dropped
    assert list(out["date"]) == list(pd.date_range("2025-01-06", periods=5, freq="7D"))
    assert (out["branded_impressions"] == 700).all() and (out["nonbrand_impressions"] == 6300).all()
    assert (out["total_clicks"] == 280).all()


def test_brand_regex_escapes_and_passes_patterns_through():
    assert cx.brand_regex(["Acme+", " ", "a(b)"]) == r"(?i)(acme\+|a\(b\))"
    assert cx.brand_regex(r"^acme") == r"^acme"
    with pytest.raises(ValueError):
        cx.brand_regex([" "])


# ---------------------------------------------------------------------- GA4
class FakeGA4:
    """run_report(request) -> rows of dimension_values and metric_values, with row_count."""

    def __init__(self):
        self.requests = []
        regions = ["Missouri", "Kansas"]
        self.all = [NS(dimension_values=[NS(value=d.strftime("%Y%m%d")), NS(value=r)],
                       metric_values=[NS(value="5"), NS(value="2"), NS(value="12.5")])
                    for d in DAYS for r in regions]

    def run_report(self, request):
        self.requests.append(request)
        o, n = request["offset"], request["limit"]
        return NS(rows=self.all[o:o + n], row_count=len(self.all))


def test_ga4_pages_and_sums_by_region():
    fake = FakeGA4()
    out = cx.ga4("12345", "2025-01-01", "2025-02-11", by="region", client=fake, page_size=30)
    assert fake.requests[0]["property"] == "properties/12345"
    assert [m["name"] for m in fake.requests[0]["metrics"]] == ["sessions", "keyEvents", "totalRevenue"]
    assert len(fake.requests) == 3                        # 84 rows at 30 a page
    assert list(out.columns) == ["date", "region", "sessions", "key_events", "total_revenue"]
    assert len(out) == 10 and (out["sessions"] == 35).all() and np.allclose(out["total_revenue"], 87.5)


# --------------------------------------------------------------- Google Ads
class FakeAds:
    """get_service("GoogleAdsService").search_stream(customer_id, query) -> batches of rows."""

    def __init__(self):
        self.calls = []

    def get_service(self, name):
        assert name == "GoogleAdsService"
        return self

    def search_stream(self, customer_id, query):
        self.calls.append((customer_id, query))
        camps = [("Brand Search", "SEARCH", 50_000_000), ("PMax Q1", "PERFORMANCE_MAX", 20_000_000),
                 ("YouTube Awareness", "VIDEO", 30_000_000)]
        rows = []
        for d in DAYS:
            for name, typ, micros in camps:
                r = NS(segments=NS(date=d.strftime("%Y-%m-%d"), geo_target_metro="geoTargetConstants/200616"),
                       campaign=NS(name=name, advertising_channel_type=NS(name=typ)),
                       metrics=NS(cost_micros=micros, impressions=1000, clicks=20))
                rows.append(r)
        return [NS(results=rows[:60]), NS(results=rows[60:])]


def test_google_ads_by_type_and_by_campaign_name():
    fake = FakeAds()
    out = cx.google_ads("123-456-7890", "2025-01-01", "2025-02-11", client=fake, include_volume=True)
    cid, q = fake.calls[0]
    assert cid == "1234567890" and "FROM campaign" in q and "BETWEEN '2025-01-01' AND '2025-02-11'" in q
    assert {"search", "performance_max", "video", "search_impressions", "video_clicks"} <= set(out.columns)
    assert np.allclose(out["search"], 350.0) and np.allclose(out["video_clicks"], 140)
    named = cx.google_ads("1234567890", "2025-01-01", "2025-02-11", client=FakeAds(),
                          channels={"brand_search": "brand", "youtube": "youtube"})
    assert set(named.columns) == {"date", "brand_search", "youtube", "other"}
    assert np.allclose(named["other"], 140.0)


def test_google_ads_geo_query_and_column():
    fake = FakeAds()
    out = cx.google_ads("1", "2025-01-01", "2025-02-11", client=fake, geo="metro")
    assert "FROM geographic_view" in fake.calls[0][1] and "segments.geo_target_metro" in fake.calls[0][1]
    assert set(out["metro"]) == {"geoTargetConstants/200616"}
    with pytest.raises(ValueError):
        cx.google_ads("1", "2025-01-01", "2025-02-11", client=FakeAds(), geo="dma")


# ---------------------------------------------------------- weeks and joins
def test_to_weekly_week_ending_and_complete_flag():
    d = pd.DataFrame({"date": DAYS, "x": 1.0})
    sat = cx.to_weekly(d, week_ending="SAT")
    assert (sat["date"].dt.dayofweek == 6).all()           # weeks run Sunday to Saturday
    full = cx.to_weekly(d, complete=False)
    assert full["x"].iloc[0] == 5 and full["x"].iloc[-1] == 2
    with pytest.raises(ValueError):
        cx.to_weekly(d, week_ending="FUNDAY")


def test_join_weekly_keeps_common_weeks_and_rejects_clashes():
    a = pd.DataFrame({"date": pd.date_range("2025-01-06", periods=4, freq="7D"), "sales": 1.0})
    b = pd.DataFrame({"date": pd.date_range("2025-01-13", periods=4, freq="7D"), "search": 2.0})
    out = cx.join_weekly(a, b)
    assert len(out) == 3 and list(out.columns) == ["date", "sales", "search"]
    with pytest.raises(ValueError):
        cx.join_weekly(a, a)


# ------------------------------------------------------------- BigQuery SQL
def test_export_sql_is_well_formed_and_quoted():
    sql = cx.search_console_export_sql("searchconsole", ["O'Neil"], "2025-01-01", "2025-03-31", project="p-1")
    assert "`p-1.searchconsole.searchdata_site_impression`" in sql
    assert r"REGEXP_CONTAINS(query, '(?i)(o\'neil)')" in sql and "search_type = 'WEB'" in sql
    g = cx.ga4_export_sql("analytics_123", "2025-01-01", "2025-03-31", events=["purchase", "generate_lead"], by="region")
    assert "_TABLE_SUFFIX BETWEEN '20250101' AND '20250331'" in g and "geo.region AS region" in g
    ads = cx.google_ads_transfer_sql("ads", "123-456-7890", "2025-01-01", "2025-03-31")
    assert "`ads.ads_CampaignBasicStats_1234567890`" in ads and "_DATA_DATE = _LATEST_DATE" in ads
    for bad in (lambda: cx.search_console_export_sql("x`; DROP", ["a"], "2025-01-01", "2025-01-02"),
                lambda: cx.ga4_export_sql("a", "2025-01-01", "2025-01-02", events=["x; drop"]),
                lambda: cx.ga4_export_sql("a", "2025-01-01", "2025-01-02", by="dma")):
        with pytest.raises(ValueError):
            bad()


def test_ads_channels_from_transfer_shaped_rows():
    long = pd.DataFrame({"date": ["2025-01-06"] * 3, "campaign": ["Brand", "Generic", "Video"],
                         "channel_type": ["SEARCH", "SEARCH", "VIDEO"], "spend": [1.0, 2.0, 4.0],
                         "impressions": [1, 1, 1], "clicks": [0, 0, 0]})
    out = cx.ads_channels(long)
    assert out.loc[0, "search"] == 3.0 and out.loc[0, "video"] == 4.0
    dropped = cx.ads_channels(long, channels={"brand": "^brand"}, other=None)
    assert list(dropped.columns) == ["date", "brand"]


def test_missing_client_library_says_how_to_install(monkeypatch):
    import builtins
    real = builtins.__import__

    def block(name, *a, **k):
        if name.startswith("google"):
            raise ImportError(name)
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", block)
    with pytest.raises(ImportError, match=r"papilon\[google\]"):
        cx.ga4("1", "2025-01-01", "2025-01-31")
