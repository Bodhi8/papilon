# Google data: Search Console, GA4 and Google Ads

`papilon.connectors` pulls daily data from Google's APIs with your own credentials
and returns weekly tables ready for `MMM`, `GeoMMM` or `MediatedMMM`.

```bash
pip install "papilon[google]"
```

Credentials come from the call (`credentials=`) or from Google's application default
credentials (`gcloud auth application-default login`, or a service account with
read access to the property). Papilon stores none of them.

## Pulling the data

```python
from papilon import connectors as cx

# Branded and non-branded search, the stand-in for branded search volume
search = cx.search_console("sc-domain:acme.com", "2025-09-01", "2026-12-06",
                           brand_terms=["acme", "acmee"], country="usa")

# Outcomes from GA4
ga = cx.ga4("123456789", "2025-09-01", "2026-12-06", metrics=["keyEvents", "totalRevenue"])

# Spend by channel from Google Ads, grouped by campaign name
ads = cx.google_ads("123-456-7890", "2025-09-01", "2026-12-06",
                    channels={"brand_search": "brand", "youtube": "youtube|video", "pmax": "pmax"})

df = cx.join_weekly(ga, ads, search)      # the weeks every source covers
```

Weeks run Monday to Sunday by default (`week_ending="SUN"`) and are labelled by
their Monday. A partial first or last week is dropped, so it does not look like a
drop in spend; a short week inside the window is kept, with a warning. Spend from
channels Google does not see (TV, radio, other platforms) joins the same way from
a CSV or warehouse table.

| Connector | Returns | Notes |
|---|---|---|
| `search_console` | `branded_*`, `nonbrand_*`, `total_*` impressions and clicks | Branded means the query matches a brand term. Country is the only geography. |
| `ga4` | the metrics you ask for, in snake case | `by="region"` or `"city"` adds a region column for a geo model. Additive metrics only. |
| `google_ads` | one spend column per channel; `include_volume=True` adds impressions and clicks | Channels by campaign name pattern, or by campaign type (`search`, `performance_max`, `video` and so on). `geo="region"` or `"metro"` splits by user location. |

## From BigQuery exports

Teams that already export to BigQuery can skip the APIs:

```python
from papilon import connectors as cx
from papilon.io import from_bigquery

search = cx.to_weekly(from_bigquery(cx.search_console_export_sql(
    "searchconsole", ["acme"], "2024-01-01", "2026-12-06", project="my-project"), date_col="date"))
ga = cx.to_weekly(from_bigquery(cx.ga4_export_sql(
    "analytics_123456789", "2024-01-01", "2026-12-06", events=["purchase"]), date_col="date"))
ads = cx.to_weekly(cx.ads_channels(from_bigquery(cx.google_ads_transfer_sql(
    "google_ads", "123-456-7890", "2024-01-01", "2026-12-06"), date_col="date")))
```

## Limits to know before fitting

- **Search Console keeps 16 months of data**, short of the two to three years a mix
  model wants. Turn on its bulk export to BigQuery now; it keeps history from the day
  it starts. The connector warns when asked for older dates.
- **Anonymized queries.** Queries made by very few people are left out of any
  request filtered by query, so branded totals run slightly low. The non-branded
  figure is the total minus branded, so it includes them. The bulk export leaves them
  out entirely, so its totals are lower than the API's.
- **Google Ads API access.** API calls need a developer token, and production
  accounts need Basic access or higher, which is granted to the Google Cloud
  project. The Google Ads transfer to BigQuery avoids that step.
- **GA4 key events are tracked conversions**, not total sales. They suit a web or
  lead-generation KPI better than revenue.
- **Geo targets** from Google Ads come back as resource names
  (`geoTargetConstants/200616`). Map them to your regions with Google's geo target
  list before a geo model.

The connectors are tested against fakes that return each API's documented response
format. They have not been run against a live account in Papilon's CI.
