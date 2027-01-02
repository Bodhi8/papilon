# Geo models

Regional data multiplies the evidence: each region's spend moves somewhat on its own,
which separates channels that move together nationally.

```python
df, truth = pp.make_synthetic_geo_mmm(n_geos=8)          # long: date, region, spend columns, sales
model = pp.GeoMMM(df, "sales", ["search", "social", "video"], "date", geo_col="region").fit()

model.get_roi()                  # national returns, all regions combined
model.get_roi(by_geo=True)       # one row per region and channel
model.pooling()                  # how much effects differ across regions
model.optimize_budget(total)     # national plan, each channel split across regions as it was
```

**When regions share shocks.** Real regions share weather, news and the economy. By default
`GeoMMM` treats each region's surprises as its own, and then its ranges come out too narrow.
Turn on `shared_shocks` to model the common part:

```python
model = pp.GeoMMM(df, "sales", media, "date", geo_col="region", shared_shocks=True).fit()
model.shared_noise               # share of each region's noise that is common to all
```

Simulated brands with 12 regions, 60 per row (`benchmarks/geo_shared.py`). "Held" is how often
the 90% range held the true return; "error" is the mean error in return:

| Noise shared by regions | Default held | Default error | `shared_shocks` held | `shared_shocks` error | National `MMM` held | National `MMM` error |
|---|---|---|---|---|---|---|
| None | 87% | 0.20 | 91% | 0.20 | 91% | 0.25 |
| Half, unevenly | 62% | 0.36 | 92% | 0.21 | 96% | 0.36 |
| Three quarters | 52% | 0.44 | 90% | 0.17 | 96% | 0.39 |

The size of the shared part is estimated once from a rough fit and then treated as known. The
simulation has a single common shock. Shocks that hit only a group of neighbouring regions are not
modelled, so still confirm large moves with a [geo experiment](geo-experiments.md).

**How it works.** Curve shapes (carryover, saturation) are shared by all regions, in each
region's own spend units, so a small region and a large one saturate at the same share
of their usual spend. Each region has its own effect size, drawn around a pooled effect
with a spread the data estimates: regions with little information borrow from the rest.

Given the shapes, the model is linear in each region's baseline and effects, so those
are integrated out exactly. Sampling runs only over the shared shapes, the pooled
effects and their spreads, about four parameters per channel whatever the number of
regions. Eight regions and three channels fit in a second or two.

A model with most of the features below switched on takes about 15 seconds.

**What it accepts.** Everything a national `MMM` does, apart from `link="log"`: organic
channels, reach and frequency, time-varying effects, changepoints, events, baseline drift,
saturation priors and return priors. Each region gets its own baseline and event effects.

**Lift tests in the regions where they ran.** Name the treated regions; the change in
spend and the lift are totals over them.

```python
model = pp.GeoMMM(df, "sales", media, "date", "region", lift_tests=[
    {"channel": "video", "start": "2026-03-02", "end": "2026-03-29", "geos": ["denver", "omaha"],
     "factor": 0, "lift": -5200, "se": 900}])
```

The test moves those regions' effects directly and the others through the pooled effect.
`GeoLiftResult.as_lift_test(..., geos=[...])` writes the row for you.

**Planning by region.**

```python
model.optimize_regions(total)                        # one budget across every region and channel
model.forecast(model.future_frame(13), by_geo=True)  # per region; the default is the total
model.backtest(13).attrs["summary"]["mape_by_region"]
model.decompose(by_geo=True)
```

Regional effects are not constrained to be positive; `pooling()` reports the share of
draws where one is negative.
