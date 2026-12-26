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

**Into the marketing mix model.** A test calibrates the MMM on the weeks it ran:

```python
row = test.result.as_lift_test("paid_social", "2026-03-02", "2026-03-29",
                               spend_change=-48_000)   # the spend the holdout regions did not get
model = pp.MMM(national_df, "sales", media, "date", lift_tests=[row])
```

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
