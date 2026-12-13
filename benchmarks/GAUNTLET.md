# The Gauntlet: geo experiment readouts on placebo tests

Haus published a placebo benchmark of geo experiment engines, ["We wish open source was good
enough"](https://www.haus.io/blog/we-wish-open-source-was-good-enough), on 96 of its own
customers' experiments. Those data are private, so this is the same test on public geo panels
and simulated ones, with every engine run on exactly the same placebos.

**The test.** Take data from before any experiment, label a random 10% to 40% of regions
treated for the last four weeks (three years for annual data) and ask each engine for the lift.
Nothing happened, so every point of lift is error. Each KPI gets 200 placebos (public panels)
or 100 (simulated), each with its own regions and window. The score per KPI is the root mean
squared placebo lift in percentage points, which Haus calls the Model Reliability Index. Lower
is better.

**Engines**, each at its own package defaults:

- **Papilon GeoLiftTest**: ridge on the control regions shrunk toward time-based regression,
  or synthetic control, whichever has the smaller error on placebo groups of control regions
  in the test's own window (69% and 31% of placebos).
- **Papilon v1**: the ridge model alone, frozen before any GeoLift or CausalImpact result was seen.
- **Meta GeoLift 2.7.5**: augsynth with no outcome model and unit fixed effects, through GeoLift's
  own `ASCMExecution` and its lift formula (its conformal p-values are skipped; they do not
  change the estimate).
- **Google CausalImpact 1.4.1**: the treated total as the response, each control region a covariate.
- **Google Meridian GeoX 1.0.1**: its TBR point estimate, through the library's own regression
  (checked against its full `analyze`).
- **Difference in differences**: the textbook two by two on group means.

**KPIs.** 14 public panels: GeoLift's sample (40 cities, 90 days); Google trimmed_match's
design example (174 regions, response and cost); Google matched_markets' sales; Meridian's
four simulated geo sets (conversions and revenue); Prop 99 cigarette sales (39 states, annual);
CausalPy's zipcode orders. 40 simulated panels with 12 to 150 regions, daily or weekly, with
regional factors, drift, autocorrelated noise, shocks and count noise, generated before
Papilon's estimator was written.

**Holding out.** 35% of the KPIs (19) were drawn at random as a development set before
Papilon's estimator was written; every design choice was made on them. The other 35 were
scored once the design was frozen. Papilon v1 was frozen before any GeoLift or CausalImpact
result was seen. Partial GeoLift results, on some held-out public panels, then showed synthetic
control doing well there, which led to the model choice in the released version. That version
was checked on the development set only, but its idea came from held-out results, so both are
reported.

![Placebo error per KPI by engine](gauntlet.png)

*a: each engine's placebo error on a KPI divided by the lowest of the five on that KPI; bar,
median over KPIs. b: Papilon against GeoLift per KPI; below the dashed line Papilon's error is
lower. The near noiseless zipcodes panel is left out of the figure (every engine under 0.05
points there), not of the tables.*

## All 54 KPIs (6,800 placebos)

| Engine | Average error | Median KPI | 90th pct KPI | Noisiest quarter | Bias | Papilon lower on |
|---|---|---|---|---|---|---|
| Papilon, ridge toward TBR only (v1) | 4.62 | 4.55 | 7.18 | 6.17 | -0.05 | 31% of KPIs |
| Papilon GeoLiftTest | 4.73 | 4.66 | 7.35 | 6.57 | -0.01 |  |
| Google CausalImpact 1.4.1 | 5.19 | 5.00 | 7.97 | 6.47 | +0.20 | 70% of KPIs |
| Meta GeoLift 2.7.5 | 5.20 | 5.00 | 8.67 | 7.65 | +0.03 | 74% of KPIs |
| Google Meridian GeoX 1.0.1 (TBR) | 6.74 | 6.71 | 11.58 | 9.85 | -0.18 | 76% of KPIs |
| Difference in differences | 23.20 | 8.27 | 68.37 | 68.99 | +2.50 | 96% of KPIs |

Error in percentage points of lift. Average: mean over KPIs of each KPI's error. Noisiest
quarter: the KPIs where difference in differences does worst. Bias: mean placebo lift. Papilon
lower on: share of KPIs where the released Papilon's error is below that engine's (so the v1
row says the released version beats v1 on 31% of KPIs).
One CausalImpact run failed; its score uses the other 6,799 placebos (the bootstrap ranges and
the figure leave that placebo out for every engine).

Papilon's average error is 9.1% (90% range 6.0 to 12.3) lower than GeoLift's, 8.8% (90% range 4.5 to 13.1)
lower than CausalImpact's and 29.8% (90% range 22.3 to 37.2) lower than Meridian GeoX's. Ranges are
90% bootstrap intervals over KPIs. Papilon v1 is 11.1% lower than GeoLift.

## The 35 held-out KPIs

| Engine | Average error | Median KPI | 90th pct KPI | Noisiest quarter | Bias | Papilon lower on |
|---|---|---|---|---|---|---|
| Papilon, ridge toward TBR only (v1) | 4.34 | 4.26 | 7.06 | 5.76 | +0.01 | 29% of KPIs |
| Papilon GeoLiftTest | 4.48 | 4.33 | 7.08 | 6.35 | +0.07 |  |
| Google CausalImpact 1.4.1 | 4.83 | 4.25 | 7.70 | 5.92 | +0.30 | 71% of KPIs |
| Meta GeoLift 2.7.5 | 4.86 | 4.74 | 8.25 | 7.15 | +0.15 | 66% of KPIs |
| Google Meridian GeoX 1.0.1 (TBR) | 6.17 | 5.87 | 10.24 | 8.70 | -0.06 | 71% of KPIs |
| Difference in differences | 22.24 | 8.30 | 35.65 | 66.07 | +2.15 | 97% of KPIs |

## The 14 public panels

| Engine | Average error | Median KPI | 90th pct KPI | Noisiest quarter | Bias | Papilon lower on |
|---|---|---|---|---|---|---|
| Meta GeoLift 2.7.5 | 4.08 | 4.93 | 7.03 | 5.67 | +0.28 | 36% of KPIs |
| Papilon GeoLiftTest | 4.10 | 4.92 | 7.14 | 5.72 | +0.30 |  |
| Papilon, ridge toward TBR only (v1) | 4.22 | 4.89 | 7.08 | 5.99 | +0.25 | 57% of KPIs |
| Google Meridian GeoX 1.0.1 (TBR) | 4.31 | 4.76 | 6.90 | 5.78 | +0.25 | 50% of KPIs |
| Google CausalImpact 1.4.1 | 4.60 | 5.47 | 7.33 | 6.72 | +0.75 | 93% of KPIs |
| Difference in differences | 5.48 | 5.99 | 7.88 | 8.61 | +0.09 | 93% of KPIs |

On public panels Papilon and GeoLift tie: Papilon's average error is -0.5% (90% range -2.2 to 0.9)
lower. Papilon is 10.9% (90% range 5.4 to 18.8) lower than CausalImpact.

## The 40 simulated panels

| Engine | Average error | Median KPI | 90th pct KPI | Noisiest quarter | Bias | Papilon lower on |
|---|---|---|---|---|---|---|
| Papilon, ridge toward TBR only (v1) | 4.76 | 4.44 | 7.24 | 5.88 | -0.25 | 22% of KPIs |
| Papilon GeoLiftTest | 4.95 | 4.61 | 7.82 | 6.10 | -0.23 |  |
| Google CausalImpact 1.4.1 | 5.39 | 4.82 | 7.99 | 6.18 | -0.18 | 62% of KPIs |
| Meta GeoLift 2.7.5 | 5.59 | 5.00 | 8.84 | 7.51 | -0.15 | 88% of KPIs |
| Google Meridian GeoX 1.0.1 (TBR) | 7.59 | 7.01 | 12.01 | 9.87 | -0.48 | 85% of KPIs |
| Difference in differences | 29.41 | 10.11 | 96.73 | 90.18 | +4.19 | 98% of KPIs |

## Ranges

Papilon's 90% range held zero in 88.8% of development placebos and
89.7% of held-out ones.

## Next to Haus's numbers

Haus reports average placebo errors of 4.79 (Haus), 6.15 (GeoLift), 6.40 (Meridian GeoX),
6.51 (CausalImpact) and 14.84 (difference in differences) on its customers' data. Its numbers
and these come from different data and cannot be compared one for one. Here the open-source
engines are closer to each other and to the best engine than in Haus's results: GeoLift and
CausalImpact are within about 10% of Papilon on average, and GeoLift ties it on public panels.
Haus's 22% to 26% gap over open source is not something these data can confirm or refute.

## What this does not test

Effect recovery on true non-zero lifts (the placebo score measures noise and bias at zero),
multi-cell tests, covariates, region selection and power planning. Haus also benchmarks
causal MMM and attribution, which this does not.

## Rerun

```
python benchmarks/gauntlet.py fetch && python benchmarks/gauntlet.py specs
python benchmarks/gauntlet.py python
Rscript benchmarks/gauntlet_engines.R 1 6800 r_results.csv
python benchmarks/gauntlet.py score
```

`score` writes every placebo's readout from every engine to `benchmarks/gauntlet_results.csv`.
