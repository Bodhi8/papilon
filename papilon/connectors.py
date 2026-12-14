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
"""Google data in: Search Console, Google Analytics 4 and Google Ads, as weekly frames.

Each connector pulls daily data from Google's API with your own credentials and
returns the weekly table a :class:`papilon.MMM` expects, one row per week (and
per region where asked):

* :func:`search_console` gives branded and non-branded search impressions and
  clicks. Branded impressions are a usable stand-in for branded search volume,
  the mediator in :class:`papilon.MediatedMMM`.
* :func:`ga4` gives outcomes: sessions, key events, revenue, by date and region.
* :func:`google_ads` gives spend, impressions and clicks per channel, grouped by
  campaign name or campaign type.

For teams that already export to BigQuery, :func:`search_console_export_sql`,
:func:`ga4_export_sql` and :func:`google_ads_transfer_sql` write the matching
queries for :func:`papilon.io.from_bigquery`.

The client libraries are optional (``pip install "papilon[google]"``) and are
imported only when a connector runs. Credentials come from the caller or from
Google's application default credentials; Papilon stores none of them.

Limits worth knowing before a fit:

* Search Console keeps 16 months of data, shorter than the two to three years a
  mix model wants. Start its bulk export to BigQuery now to build history.
  Queries made by very few people (anonymized queries) are left out of any
  request filtered by query, so branded totals run slightly low. The API's only
  geography is country.
* Google Ads API calls need a developer token whose Google Cloud project has
  Basic access or higher for production accounts. The Google Ads transfer to
  BigQuery avoids that step.
* GA4 key events are tracked conversions, not total sales.
"""

from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd

__all__ = [
    "search_console", "ga4", "google_ads", "to_weekly", "join_weekly", "ads_channels", "brand_regex",
    "search_console_export_sql", "ga4_export_sql", "google_ads_transfer_sql",
]

SEARCH_CONSOLE_SCOPE = "https://www.googleapis.com/auth/webmasters.readonly"
ANALYTICS_SCOPE = "https://www.googleapis.com/auth/analytics.readonly"
_DAYS = ("MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN")
_RE2_SPECIAL = set("\\.^$|?*+()[]{}")
_GEO_ADS = {"country": "geographic_view.country_criterion_id", "region": "segments.geo_target_region",
            "metro": "segments.geo_target_metro", "city": "segments.geo_target_city"}
_GEO_GA4_EXPORT = {"country": "geo.country", "region": "geo.region", "metro": "geo.metro", "city": "geo.city"}


def _need(module: str, extra: str = "google"):
    raise ImportError(f'this connector needs {module}: pip install "papilon[{extra}]"')


def _credentials(credentials, scopes):
    if credentials is not None:
        return credentials
    try:
        import google.auth
    except ImportError:
        _need("google-auth")
    creds, _ = google.auth.default(scopes=scopes)
    return creds


def _ymd(d) -> str:
    return pd.Timestamp(d).strftime("%Y-%m-%d")


def _snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def brand_regex(terms) -> str:
    """A case-insensitive RE2 pattern matching any of ``terms`` (a list), or ``terms`` itself if a string."""
    if isinstance(terms, str):
        return terms
    terms = [t.strip() for t in terms if t and t.strip()]
    if not terms:
        raise ValueError("give at least one brand term")
    esc = ["".join("\\" + ch if ch in _RE2_SPECIAL else ch for ch in t.lower()) for t in terms]
    return "(?i)(" + "|".join(esc) + ")"


# ------------------------------------------------------------------ weekly
def to_weekly(df: pd.DataFrame, date_col: str = "date", by: str | list[str] | None = None,
              week_ending: str = "SUN", complete: bool = True) -> pd.DataFrame:
    """Sum daily rows into weeks, labelled by each week's first day.

    ``week_ending`` is the last day of the week (``"SUN"`` gives Monday-to-Sunday
    weeks). With ``complete=True`` a first or last week with fewer than seven days
    of data is dropped, so a partial week does not look like a drop in spend.
    Numeric columns are summed; ``by`` columns (a region) are kept as keys.
    """
    end = week_ending.upper()[:3]
    if end not in _DAYS:
        raise ValueError(f"week_ending must be one of {_DAYS}")
    start_dow = (_DAYS.index(end) + 1) % 7
    keys = [by] if isinstance(by, str) else list(by or [])
    d = df.copy()
    d[date_col] = pd.to_datetime(d[date_col])
    d["_week"] = d[date_col] - pd.to_timedelta((d[date_col].dt.dayofweek - start_dow) % 7, unit="D")
    num = [c for c in d.columns if c not in keys + [date_col, "_week"] and pd.api.types.is_numeric_dtype(d[c])]
    g = d.groupby(keys + ["_week"], sort=True)
    out = g[num].sum().reset_index()
    out["_days"] = g[date_col].nunique().to_numpy()
    edges = set()
    for _, part in (out.groupby(keys) if keys else [(None, out)]):
        if len(part):
            edges |= {part.index[0], part.index[-1]}
    short = out["_days"] < 7
    inner = out[short & ~out.index.isin(list(edges))]
    if complete:
        out = out[~(short & out.index.isin(list(edges)))]
    if len(inner):
        n = len(inner)
        warnings.warn(f"{n} week{'s' if n > 1 else ''} inside the window {'have' if n > 1 else 'has'} "
                      "fewer than seven days of data", stacklevel=2)
    out = out.drop(columns="_days").rename(columns={"_week": date_col})
    return out[[date_col] + keys + num].reset_index(drop=True)


def join_weekly(*frames: pd.DataFrame, date_col: str = "date", how: str = "inner") -> pd.DataFrame:
    """Join weekly frames on the date (and any key column they all share, such as a region).

    The default inner join keeps the weeks every source covers, which is the window
    a model can use. Columns that appear in more than one frame raise.
    """
    if not frames:
        raise ValueError("give at least one frame")
    keys = [date_col] + [c for c in frames[0].columns if c != date_col
                         and all(c in f.columns for f in frames[1:]) and not pd.api.types.is_numeric_dtype(frames[0][c])]
    out = frames[0]
    for f in frames[1:]:
        clash = (set(out.columns) & set(f.columns)) - set(keys)
        if clash:
            raise ValueError(f"columns in more than one frame: {sorted(clash)}")
        out = out.merge(f, on=keys, how=how)
    return out.sort_values(keys, ignore_index=True)


# ---------------------------------------------------------- Search Console
def _sc_rows(service, site_url, body, row_limit):
    rows, start = [], 0
    while True:
        resp = service.searchanalytics().query(
            siteUrl=site_url, body=body | {"rowLimit": row_limit, "startRow": start}).execute()
        got = resp.get("rows", [])
        rows += got
        if len(got) < row_limit:
            return rows
        start += row_limit


def search_console(site_url: str, start, end, brand_terms, country: str | None = None,
                   search_type: str = "web", data_state: str = "final", credentials=None, service=None,
                   weekly: bool = True, week_ending: str = "SUN", row_limit: int = 25000) -> pd.DataFrame:
    """Branded and non-branded Google Search impressions and clicks for a Search Console property.

    ``site_url`` is the property as Search Console names it (``"sc-domain:example.com"``
    or ``"https://www.example.com/"``). ``brand_terms`` is a list of brand names and
    misspellings, or one RE2 pattern; queries containing any of them count as
    branded. ``country`` is an ISO 3166-1 alpha-3 code in lower case (``"usa"``).

    Two requests are made per page of dates: branded queries (a regex filter on the
    query) and all queries. Non-branded is the difference, so it includes the
    anonymized queries the branded request cannot see. Dates are Pacific Time.

    Returns columns ``date``, ``branded_impressions``, ``branded_clicks``,
    ``nonbrand_impressions``, ``nonbrand_clicks``, ``total_impressions`` and
    ``total_clicks``, weekly unless ``weekly=False``.
    """
    if pd.Timestamp(start) < pd.Timestamp.today().normalize() - pd.DateOffset(months=16):
        warnings.warn("Search Console keeps 16 months of data; earlier dates come back empty. "
                      "Its bulk export to BigQuery keeps history from the day it starts.", stacklevel=2)
    if service is None:
        try:
            from googleapiclient.discovery import build
        except ImportError:
            _need("google-api-python-client")
        service = build("searchconsole", "v1", credentials=_credentials(credentials, [SEARCH_CONSOLE_SCOPE]),
                        cache_discovery=False)
    base = {"startDate": _ymd(start), "endDate": _ymd(end), "dimensions": ["date"],
            "type": search_type, "dataState": data_state}
    geo = [{"dimension": "country", "operator": "equals", "expression": country.lower()}] if country else []
    brand_filter = [{"dimension": "query", "operator": "includingRegex", "expression": brand_regex(brand_terms)}]
    parts = {}
    for name, filters in (("branded", brand_filter + geo), ("total", geo)):
        body = base | ({"dimensionFilterGroups": [{"groupType": "and", "filters": filters}]} if filters else {})
        rows = _sc_rows(service, site_url, body, row_limit)
        parts[name] = pd.DataFrame({"date": [r["keys"][0] for r in rows],
                                    f"{name}_impressions": [float(r.get("impressions", 0)) for r in rows],
                                    f"{name}_clicks": [float(r.get("clicks", 0)) for r in rows]})
    out = parts["total"].merge(parts["branded"], on="date", how="left").fillna(0.0)
    out["date"] = pd.to_datetime(out["date"])
    for m in ("impressions", "clicks"):
        out[f"nonbrand_{m}"] = (out[f"total_{m}"] - out[f"branded_{m}"]).clip(lower=0)
    out = out[["date", "branded_impressions", "branded_clicks", "nonbrand_impressions", "nonbrand_clicks",
               "total_impressions", "total_clicks"]].sort_values("date", ignore_index=True)
    return to_weekly(out, week_ending=week_ending) if weekly else out


# --------------------------------------------------------------------- GA4
def ga4(property_id: str | int, start, end, metrics=("sessions", "keyEvents", "totalRevenue"),
        by: str | None = None, credentials=None, client=None, weekly: bool = True,
        week_ending: str = "SUN", page_size: int = 100000) -> pd.DataFrame:
    """Daily GA4 metrics from the Data API, summed into weeks.

    ``metrics`` are GA4 API names (``sessions``, ``keyEvents``, ``totalRevenue``,
    ``purchaseRevenue``, ``newUsers``); columns come back in snake case
    (``key_events``). ``by`` adds one dimension as a key, usually ``"region"`` or
    ``"city"`` for a geo model. Only additive metrics belong here: a weekly sum of a
    rate or of users is not meaningful.
    """
    if client is None:
        try:
            from google.analytics.data_v1beta import BetaAnalyticsDataClient
        except ImportError:
            _need("google-analytics-data")
        client = BetaAnalyticsDataClient(credentials=_credentials(credentials, [ANALYTICS_SCOPE]))
    metrics = list(metrics)
    dims = ["date"] + ([by] if by else [])
    rows, offset = [], 0
    while True:
        resp = client.run_report(request={
            "property": f"properties/{property_id}", "dimensions": [{"name": d} for d in dims],
            "metrics": [{"name": m} for m in metrics],
            "date_ranges": [{"start_date": _ymd(start), "end_date": _ymd(end)}],
            "limit": page_size, "offset": offset})
        got = list(resp.rows)
        rows += got
        offset += len(got)
        if not got or offset >= int(getattr(resp, "row_count", 0) or 0):
            break
    data = {d: [r.dimension_values[i].value for r in rows] for i, d in enumerate(dims)}
    for j, m in enumerate(metrics):
        data[_snake(m)] = [float(r.metric_values[j].value or 0) for r in rows]
    out = pd.DataFrame(data, columns=dims + [_snake(m) for m in metrics])
    out["date"] = pd.to_datetime(out["date"], format="%Y%m%d")
    out = out.sort_values(dims, ignore_index=True)
    return to_weekly(out, by=by, week_ending=week_ending) if weekly else out


# -------------------------------------------------------------- Google Ads
def _ads_query(start, end, geo):
    if geo is not None and geo not in _GEO_ADS:
        raise ValueError(f"geo must be one of {sorted(_GEO_ADS)}")
    fields = ["segments.date", "campaign.name", "campaign.advertising_channel_type",
              "metrics.cost_micros", "metrics.impressions", "metrics.clicks"] + ([_GEO_ADS[geo]] if geo else [])
    src = "geographic_view" if geo else "campaign"
    return (f"SELECT {', '.join(fields)} FROM {src} "
            f"WHERE segments.date BETWEEN '{_ymd(start)}' AND '{_ymd(end)}'")


def _attr(obj, path):
    for p in path.split("."):
        obj = getattr(obj, p)
    return obj


def ads_channels(long: pd.DataFrame, channels: dict[str, str] | None = None, by: str = "channel_type",
                 geo_col: str | None = None, include_volume: bool = False, other: str | None = "other") -> pd.DataFrame:
    """Turn one row per day and campaign into one spend column per channel.

    ``channels`` maps a channel name to a regular expression on the campaign name,
    tried in order (``{"brand_search": "brand", "pmax": "pmax|performance"}``);
    campaigns matching none go to ``other`` (or are dropped when ``other=None``).
    Without ``channels``, campaigns are grouped ``by`` their Google Ads type
    (``search``, ``performance_max``, ``video``, ``display``, ``shopping``,
    ``demand_gen``). ``long`` needs ``date``, ``campaign``, ``channel_type`` and
    ``spend`` (plus ``impressions`` and ``clicks`` for ``include_volume``).
    """
    d = long.copy()
    if channels:
        pats = [(name, re.compile(rx, re.IGNORECASE)) for name, rx in channels.items()]
        d["channel"] = [next((n for n, p in pats if p.search(str(c))), other) for c in d["campaign"]]
        d = d[d["channel"].notna()]
    elif by == "channel_type":
        d["channel"] = d["channel_type"].astype(str).str.lower()
    elif by == "campaign":
        d["channel"] = d["campaign"].astype(str)
    else:
        raise ValueError('by must be "channel_type" or "campaign"')
    keys = ["date"] + ([geo_col] if geo_col else [])
    vals = ["spend"] + (["impressions", "clicks"] if include_volume else [])
    wide = d.pivot_table(index=keys, columns="channel", values=vals, aggfunc="sum", fill_value=0.0)
    wide.columns = [ch if v == "spend" else f"{ch}_{v}" for v, ch in wide.columns]
    wide = wide.reset_index()
    wide["date"] = pd.to_datetime(wide["date"])
    return wide.sort_values(keys, ignore_index=True)


def google_ads(customer_id: str | int, start, end, channels: dict[str, str] | None = None,
               by: str = "channel_type", geo: str | None = None, include_volume: bool = False,
               client=None, config_path: str | None = None, login_customer_id: str | None = None,
               weekly: bool = True, week_ending: str = "SUN") -> pd.DataFrame:
    """Google Ads spend (and optionally impressions and clicks) per channel per week.

    ``client`` is a ``google.ads.googleads.client.GoogleAdsClient``; without one it
    is loaded from ``config_path`` (a google-ads.yaml) or from environment
    variables. ``login_customer_id`` is the manager account, when there is one.
    Channels are built by :func:`ads_channels`. ``geo`` (``"region"``,
    ``"metro"``, ``"city"`` or ``"country"``) splits by the user's location and
    returns Google's geo target resource names (``geoTargetConstants/200616``);
    map them to your regions with Google's geo target list. Spend is in the
    account's currency.
    """
    if client is None:
        try:
            from google.ads.googleads.client import GoogleAdsClient
        except ImportError:
            _need("google-ads")
        client = (GoogleAdsClient.load_from_storage(config_path) if config_path
                  else GoogleAdsClient.load_from_env())
    if login_customer_id:
        client.login_customer_id = str(login_customer_id).replace("-", "")
    service = client.get_service("GoogleAdsService")
    stream = service.search_stream(customer_id=str(customer_id).replace("-", ""), query=_ads_query(start, end, geo))
    recs = []
    for batch in stream:
        for r in batch.results:
            ct = _attr(r, "campaign.advertising_channel_type")
            rec = {"date": _attr(r, "segments.date"), "campaign": _attr(r, "campaign.name"),
                   "channel_type": getattr(ct, "name", str(ct)),
                   "spend": _attr(r, "metrics.cost_micros") / 1e6,
                   "impressions": float(_attr(r, "metrics.impressions")),
                   "clicks": float(_attr(r, "metrics.clicks"))}
            if geo:
                rec[geo] = str(_attr(r, _GEO_ADS[geo]))
            recs.append(rec)
    cols = ["date", "campaign", "channel_type", "spend", "impressions", "clicks"] + ([geo] if geo else [])
    long = pd.DataFrame(recs, columns=cols)
    if long.empty:
        raise ValueError("Google Ads returned no rows for that account and date range")
    wide = ads_channels(long, channels=channels, by=by, geo_col=geo, include_volume=include_volume)
    return to_weekly(wide, by=geo, week_ending=week_ending) if weekly else wide


# ------------------------------------------------------------ BigQuery SQL
def _ident(name: str, what: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_\-]+(\.[A-Za-z0-9_\-]+)?", str(name)):
        raise ValueError(f"{what} {name!r} is not a plain BigQuery identifier")
    return str(name)


def _table(project, dataset, table):
    parts = ([_ident(project, "project")] if project else []) + [_ident(dataset, "dataset"), table]
    return "`" + ".".join(parts) + "`"


def _bq_string(s: str) -> str:
    return "'" + str(s).replace("\\", "\\\\").replace("'", "\\'") + "'"


def search_console_export_sql(dataset: str, brand_terms, start, end, project: str | None = None,
                              country: str | None = None, search_type: str = "WEB") -> str:
    """BigQuery SQL for the Search Console bulk export: daily branded and non-branded totals.

    Reads ``searchdata_site_impression``. The bulk export leaves anonymized queries
    out entirely, so its totals are lower than the API's. Run it with
    :func:`papilon.io.from_bigquery` and pass the result to :func:`to_weekly`.
    """
    rx = _bq_string(brand_regex(brand_terms))
    where = [f"data_date BETWEEN DATE {_bq_string(_ymd(start))} AND DATE {_bq_string(_ymd(end))}",
             f"search_type = {_bq_string(search_type.upper())}"]
    if country:
        where.append(f"country = {_bq_string(country.lower())}")
    b = f"REGEXP_CONTAINS(query, {rx})"
    return (f"SELECT data_date AS date,\n"
            f"  SUM(IF({b}, impressions, 0)) AS branded_impressions,\n"
            f"  SUM(IF({b}, clicks, 0)) AS branded_clicks,\n"
            f"  SUM(IF({b}, 0, impressions)) AS nonbrand_impressions,\n"
            f"  SUM(IF({b}, 0, clicks)) AS nonbrand_clicks\n"
            f"FROM {_table(project, dataset, 'searchdata_site_impression')}\n"
            f"WHERE {' AND '.join(where)}\nGROUP BY date\nORDER BY date")


def ga4_export_sql(dataset: str, start, end, events=("purchase",), by: str | None = None,
                   project: str | None = None) -> str:
    """BigQuery SQL for the GA4 export: daily sessions, counts of ``events`` and purchase revenue.

    Reads the daily ``events_*`` tables. ``by`` is ``"region"``, ``"metro"``,
    ``"city"`` or ``"country"``. Sessions are distinct user and session id pairs.
    """
    if by is not None and by not in _GEO_GA4_EXPORT:
        raise ValueError(f"by must be one of {sorted(_GEO_GA4_EXPORT)}")
    sel = ["PARSE_DATE('%Y%m%d', event_date) AS date"] + ([f"{_GEO_GA4_EXPORT[by]} AS {by}"] if by else [])
    sel.append("COUNT(DISTINCT CONCAT(user_pseudo_id, '.', CAST((SELECT value.int_value FROM UNNEST(event_params) "
               "WHERE key = 'ga_session_id') AS STRING))) AS sessions")
    for e in events:
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", str(e)):
            raise ValueError(f"event name {e!r} is not a plain GA4 event name")
        sel.append(f"COUNTIF(event_name = {_bq_string(e)}) AS {e}")
    sel.append("SUM(IF(event_name = 'purchase', ecommerce.purchase_revenue, 0)) AS purchase_revenue")
    s, e_ = pd.Timestamp(start).strftime("%Y%m%d"), pd.Timestamp(end).strftime("%Y%m%d")
    group = "date" + (f", {by}" if by else "")
    return (f"SELECT {', '.join(sel)}\nFROM {_table(project, dataset, 'events_*')}\n"
            f"WHERE _TABLE_SUFFIX BETWEEN '{s}' AND '{e_}'\nGROUP BY {group}\nORDER BY {group}")


def google_ads_transfer_sql(dataset: str, customer_id: str | int, start, end, project: str | None = None) -> str:
    """BigQuery SQL for the Google Ads transfer: daily spend, impressions and clicks per campaign.

    Joins ``ads_CampaignBasicStats_<customer_id>`` to the latest snapshot of
    ``ads_Campaign_<customer_id>`` for names and types. The result has the columns
    :func:`ads_channels` expects.
    """
    cid = _ident(str(customer_id).replace("-", ""), "customer id")
    stats, camp = _table(project, dataset, f"ads_CampaignBasicStats_{cid}"), _table(project, dataset, f"ads_Campaign_{cid}")
    return (f"SELECT s.segments_date AS date, c.campaign_name AS campaign,\n"
            f"  c.campaign_advertising_channel_type AS channel_type,\n"
            f"  SUM(s.metrics_cost_micros) / 1e6 AS spend, SUM(s.metrics_impressions) AS impressions,\n"
            f"  SUM(s.metrics_clicks) AS clicks\n"
            f"FROM {stats} AS s\n"
            f"JOIN (SELECT DISTINCT campaign_id, campaign_name, campaign_advertising_channel_type\n"
            f"      FROM {camp} WHERE _DATA_DATE = _LATEST_DATE) AS c USING (campaign_id)\n"
            f"WHERE s.segments_date BETWEEN DATE {_bq_string(_ymd(start))} AND DATE {_bq_string(_ymd(end))}\n"
            f"GROUP BY date, campaign, channel_type\nORDER BY date, campaign")
