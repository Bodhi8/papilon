# Geo experiments

A geo experiment changes spend in some regions and leaves the rest alone. `GeoLiftTest`
reads it out: the lift in the treated regions against a counterfactual built from the
regions left alone, with a 90% range.

```python
import papilon as pp

test = pp.GeoLiftTest(df, "sales", "date", "region",
                      treated=["denver", "omaha", "tulsa"],
                      start="2026-03-02", end="2026-03-29").fit()
test.result.summary()        # lift in percent, 90% range, incremental sales and its standard error
test.result.series           # observed and counterfactual per period in the test
test.result.weights          # how much each control region counts
```

**How it works.** Each control region is divided by its own pre-period average, so a
small region and a large one enter on the same footing. The treated regions' total is
regressed on those control series with a ridge penalty that shrinks toward time-based
regression (TBR: every control region weighted equally, one slope). The penalty is the
number of control regions over the number of pre-period periods. A short pre-period
with many regions therefore falls back to TBR. A long one can weight the regions that
track the treated group best.

**The range.** Groups of control regions the size of the treated group are read out over
the test window as if they had been treated. Their true lift is zero, so the spread of
their readouts is the error of this design on this data. On 6,800 placebo tests the 90%
range held zero about 90% of the time. With too few control regions, windows inside the
pre-period are used instead.

**Check the design before you run it.** `placebo_error()` runs placebo tests on your own
pre-period data:

```python
pp.GeoLiftTest(df, "sales", "date", "region", treated, start, end).placebo_error(n=200)
# {'placebo_error': 3.1, 'bias': -0.1, 'range_holds_zero': 0.9, ...}
```

`placebo_error` is the root mean squared lift, in percentage points, when nothing happened:
the smallest lift this design can tell from noise is about twice that.

**Into the marketing mix model.** A test calibrates the MMM on the weeks it ran. Tell the model
what the test regions ran (`factor`: 0 for a full stop, 2 for doubled spend) and how large they
are (`treated_share`). `as_lift_test` divides the lift and its standard error by that share, so
the row says what the same change would have done everywhere:

```python
treated = ["denver", "omaha", "tulsa"]
before = df[df.date < "2026-03-02"].groupby("region")["paid_social"].sum()
share = before[treated].sum() / before.sum()       # test regions' share of the channel's spend

row = test.result.as_lift_test("paid_social", "2026-03-02", "2026-03-29", factor=0, treated_share=share)
row["readout"] = 0      # weeks after the test that the measured lift includes

national = df.groupby("date", as_index=False)[["sales"] + media].sum()
model = pp.MMM(national, "sales", media, "date", lift_tests=[row])
```

National spend in the test weeks already includes the change the test made. The row carries
`share_changed`, so the model works back to the spend there would have been without the test and
measures the lift from there. The scaling assumes the test regions respond like the rest of the country.

To fit only the regions the test left alone, divide by their spend and say the data has no test in it:
`share = before[treated].sum() / before.drop(treated).sum()`, then
`as_lift_test(..., treated_share=share, data_has_test=False)`.

**Do not enter a regional test as `spend_change`.** Three regions going dark might cut national
spend by a fifth. Given that total, the model reads a small cut everywhere, a gentle move along the
top of the curve, when the test was a drop to zero in a few places. `as_lift_test` now warns when it
gets neither `treated_share` nor `geos`. On 100 simulated brands with known returns, 6 of 30 regions
changed spend for six weeks. The median error in the channel's return on ad spend was:

| How the test entered the model | Full stop | Doubled spend | Tripled spend |
|---|---|---|---|
| `factor` and `treated_share`, fitted on national totals | 11.3% | 36.9% | 37.0% |
| `factor` and `treated_share`, fitted on the untouched regions | 12.0% | 35.1% | 36.4% |
| `spend_change`, fitted on national totals | 32.1% | 34.5% | 34.7% |

With 15 of the 30 regions dark, the error was 16.3% on national totals and 38.9% without `share_changed`.
The old route raises an error once the dark regions held more than half of spend, because the cut is
larger than the spend left on record.

The correction matters for a full stop. For spend increases it does not lower the error in today's
return. The model's 90% range held the true return on 76 of the 100 brands after a full stop on
national totals, so read it as somewhat narrow: budgets here follow demand the model never sees. With
[`noise="ar1"`](model-families.md) it held on 86.
`python -m tests.test_regional_lift_test 100` reproduces the table to within a few tenths of a point, and
[Geo Holdout Test or Spend Increase?](https://papilon-mmm.com/articles/geo-holdout-test-or-spend-increase/)
describes the simulation.

A [regional model](geo.md) needs no scaling: pass the test regions as `geos`.

**How it compares.** The [placebo benchmark](../benchmarks/PLACEBO_BENCHMARK.md) scores Papilon,
Meta GeoLift, Google CausalImpact, Google Meridian GeoX and difference in differences on
the same placebo tests.

**Choosing the regions.** `design_geo_test` tries groups of regions on past windows where
nothing happened and keeps the group with the smallest error for each size of test:

```python
plan = pp.design_geo_test(df, "sales", "date", "region", periods=6, shares=(0.1, 0.2, 0.3))
plan[["share", "regions", "error_pct", "detectable_lift_pct", "detectable_total"]]
```

`detectable_lift_pct` is the lift the test would separate from zero four times in five. If the
channel cannot plausibly move sales that much in those regions, lengthen the test, treat
more of the country or change spend by more. Groups are chosen on half of the past windows
and scored on the other half. On 30 simulated markets of 30 regions, lifts of the stated size were detected
in 25.

**Not yet:** multi-cell tests and covariates.
