# Changelog

## Unreleased

### Added
- `GeoMMM(shared_shocks=True)`: lets weather, news and the economy hit several regions in the same
  period. Without it, ranges come out too narrow when regions share shocks, the known issue in
  1.4.0. On 60 simulated brands with 12 regions and three quarters of the noise shared, 90% ranges
  hold the true return 90% of the time, up from 52%, and the mean error in return falls from 0.44
  to 0.17. Forecasts, lift tests, saved models and `self_check` use it too. It takes about a third
  longer to fit. The default is unchanged: the same seed gives the same numbers as 1.4.0.
- `GeoMMM.shared_noise`: the share of each region's noise that is common to all.
- `benchmarks/geo_shared.py`.

## 1.4.0 (2026-12-30)

### Added
- `MMM(noise="ar1")`: unexplained sales can carry over from one period to the next. With no lift test, 90% ranges
  held the true return on 75 of 100 simulated brands, up from 57, and the median error fell from 38.8% to
  28.8%. After a regional stop they held it on 86, up from 76. Forecasts start from the last period's
  surprise. The default is unchanged. See [model families](docs/model-families.md).
- `benchmarks/noise.py`, and an `ar1` fit in `benchmarks/recovery.py`.

### Fixed
- `GeoLiftResult.as_lift_test` takes `treated_share`, the test regions' share of the channel's spend. With
  `factor`, the multiple of usual spend those regions ran, it scales the lift and its standard error up to
  the nation. The documented route, `spend_change`, made a national model read a full stop in some regions
  as a small cut everywhere. On 100 simulated brands the median error in the channel's return after a full
  stop falls from 32.1% to 11.3%. For doubled or tripled spend it does not fall.
- Lift test rows for `MMM` take `share_changed`: the share of usual spend the test changed, when the data
  already includes that change. The model then measures the lift from usual spend, not from the reduced
  spend on record. `as_lift_test` sets it. Without it, the 11.3% above is 17.8%.
- The [geo experiments](docs/geo-experiments.md) and [calibration](docs/calibration.md) guides no longer
  recommend `spend_change` for a regional test.
- `compare_carryover` dropped `changepoints` given to `MMM` or `GeoMMM`, and replaced `weibull_cdf`,
  `binomial` and `none` carryover with geometric, without a warning. It now keeps them in every
  family. Results change for models that use those settings with `compare_carryover`; refit them.

### Changed
- `as_lift_test` warns when it gets neither `treated_share` nor `geos`. The row it returns is unchanged.
- New optional parameters: `treated_share` and `data_has_test` in `as_lift_test`, and `share_changed` in lift
  test rows and `Loop.record_test`.

### Changed: `compare_carryover` chooses the curve shape from three years of data
- With at least 156 periods that span three years, `MMM.compare_carryover` fits each carryover
  family with concave and with S-shaped curves and the Bayes factor picks among all of them. The
  S-curve fits appear in the result as `"<family>, s_curve"`. Shorter data give the same numbers as
  1.3.0 for the same seed. So do models fitted with `fit`, and regional models.
- `shape="keep"` compares carryover only, as before. `shape="choose"` chooses the curve on any
  length of data.
- Why: on 60 simulated brands per track with 156 weeks, coverage of the 90% range went from 72% to
  85% on brands with unobserved launches and from 54% to 88% on S-curve brands, and stayed at 96% on
  standard brands. Plans that lost money went from 25 to 23 of 180.
- Known cost (`benchmarks/recovery.py`, 60 brands each): on brands with unobserved launches the default
  plan's promised gain went from 13.5 to 26.8 a week while its true gain went from 0.6 to 1.1. On
  standard brands it went from 3.8 to 3.9 promised and from 2.9 to 2.8 true.
- Why not on shorter data: on standard brands coverage fell from 93% to 89% at 104 weeks and from 91%
  to 85% at 80 weeks. Lengths between 104 and 156 weeks were not tested.
- Results change for anyone who calls it on three years of data without `shape`, `Loop` included when
  `carryover_candidates` is set. Fitting takes about three times as long there.
- `benchmarks/shape_history.py` and `benchmarks/SHAPE_HISTORY.md` hold the test. The leaderboard was
  rerun and has a new entry, "Papilon, concave curves", with the previous default.

### Unchanged
- For the same seed, models fitted with `fit` and regional models give the same numbers as 1.3.0, and so does
  `compare_carryover` on shorter data. The exceptions are the settings `compare_carryover` used to drop,
  listed under Fixed.
- Existing lift test rows are read as before.

### Known issue
- `GeoMMM` ranges are too narrow when regions share shocks such as weather or news. The
  [geo guide](docs/geo.md) has the size of the effect and what to do until it is fixed.

## 1.3.0 (2026-12-26)

### Added: model forms
- Carryover `weibull_cdf`, `binomial` and `none`; saturation `tanh`, `log`, `root` and `none`.
- `changepoints`: a channel's effect can step up or down on dates you name.
- `events` and `holidays()`: a separate effect for each holiday or event, with room before and after.
- `link="log"`: effects that multiply demand instead of adding to it.
- `saturate_first` and `saturation_prior`.

### Added: regional models
- `GeoMMM` now takes organic channels, reach and frequency, time-varying effects, changepoints,
  events, baseline drift, return priors and lift tests run in named regions.
- `forecast`, `backtest`, `decompose`, `monitor`, `self_check`, `value_of_lift_test`, `scenarios` and
  `response_curve` work on regional models, and `optimize_regions` splits a budget across regions and channels.

### Added: planning
- `optimize_to_target` (total or marginal return), `compare_flighting`, and in `optimize_budget`:
  `groups`, `prices`, `price_growth`, `objective="cvar"` or a function.
- `optimize_portfolio`: one budget across several fitted models.

### Added: checking
- `check_data`, `review`, `fit_metrics`, `prior_posterior`, `prior_sensitivity`, `cross_validate`,
  `compare_baselines`, `roi_over_time`, `get_cost_per_outcome` and `from_config`.

### Added: funnels, campaigns, experiments, customers and products
- `FunnelMMM`: direct and indirect returns through steps such as branded search.
- `split_channel`: returns for the campaigns inside a channel.
- `design_geo_test`: which regions to treat and the smallest lift a test can detect.
- `rfm_summary`, `rfm_segments`, `BGNBD`, `ParetoNBD`, `GammaGamma`, `ShiftedBetaGeometric`,
  `customer_lifetime_value`, `ChoiceModel`, `maxdiff_scores` and `BassDiffusion`.

### Faster
- Regional models find their starting point with batched gradients. Eight regions and three channels
  took 25 to 37 seconds and now take about one, with the same log evidence on five simulated datasets.
  National models with more than 16 sampled parameters that need the general likelihood use the same method.

### Fixed
- Reach and frequency channels: the units used for new periods and for lift tests are now those of
  the fitted data. Before, a forecast or a lift test on such a channel rescaled its history.

### Unchanged
- No default changed. National models give the same numbers as 1.2.0 for the same seed. Regional
  models differ within sampling noise.

### Changed
- The geo experiment placebo benchmark is now `benchmarks/placebo_benchmark.py` (with
  `placebo_benchmark_engines.R` and `PLACEBO_BENCHMARK.md`); its data folder variable is
  `PLACEBO_BENCHMARK_DATA`.

## 1.2.0 (2026-12-14)

### Added: geo experiment readouts
- `GeoLiftTest(data, kpi, date_col, geo_col, treated, start, end)`: the lift in treated
  regions against a counterfactual from the control regions. Ridge on size-scaled control
  regions, shrunk toward time-based regression, with the penalty set by control regions
  per pre-period. The 90% range comes from placebo groups of control regions read out over
  the test window. `placebo_error()` grades a design on the user's own pre-period data, and
  `result.as_lift_test()` turns a readout into a lift test for `MMM`.
- `benchmarks/placebo_benchmark.py`: a placebo benchmark of geo experiment readouts. Papilon, Meta GeoLift,
  Google CausalImpact, Google Meridian GeoX and difference in differences, on 6,800 placebo
  tests over 54 KPIs. Results in `benchmarks/PLACEBO_BENCHMARK.md`.

### Added: a monthly benchmark
- `benchmarks/monthly.py` and the `monthly benchmark` workflow: on the 2nd of each month,
  every leaderboard entry is scored on the leaderboard's fixed brands (seed 7), on fresh
  brands from a seed drawn at run time after the commit under test is fixed, and on that
  month's stress scenario (unobserved competitor campaigns in January 2027, competitor
  campaigns plus the hard track in February). Results append to
  `benchmarks/history.jsonl`; `benchmarks/MONTHLY.md` shows Papilon's defaults over time
  and flags any fixed-brand drop of more than five points.
- The leaderboard now enters "curve shape chosen" on all three tracks, and was rerun on
  PyCausalSim 0.7.0. Choosing the curve shape lifts 90% coverage from 70% to 83% on the
  hard track and from 55% to 84% on S-curve brands, at 95% against 98% on the standard
  track.

## 1.1.0 (2026-11-24)

### Added: a no-code scenario planner
- `scenario_planner(model, path)`: a no-code planner in one self-contained HTML file. Fixed
  budgets (downside-protected or expected), target total ROI, target marginal ROI and
  hand-built mixes; channel limits and locks; starting periods; 90% ranges and the chance
  of beating the starting mix; response curves with unsustained spend shaded; saved
  scenarios, CSV export and share links; a model results tab. Works for `MMM` and
  `GeoMMM`. `python -m papilon.planner` and the `papilon-planner` script build one from a
  CSV or a saved model; `planner_data` returns the same content as data.

## 1.0.0 (2026-11-12)

Papilon 1.0 is a production release: the public API is stable under semantic
versioning (docs/api-stability.md), every release is tested on Linux, Windows and
macOS, and fitted models can be saved, tracked, monitored and reported.

### Added: modeling
- Carryover families `geometric`, `delayed` and `weibull`; saturation families `hill`,
  `s_curve` and `logistic`; chosen per channel (`carryover=`, `saturation=`) and compared
  by Bayes factor with `compare_models`.
- Time-varying channel effects (`time_varying=[...]`) for creative wear-out, and slow
  baseline drift (`baseline_drift=`). Plans and forecasts use the latest effect.
- Reach and frequency inputs (`reach_frequency=`), with the optimal frequency reported.
- Organic channels (`organic=`), modeled with carryover and saturation, reported, and left
  out of returns and plans.
- Lift tests in the likelihood on the weeks they ran (`lift_tests=`): the model predicts the
  lift of the same spend change in the same periods, carryover included.
- `GeoMMM`: regional models with partial pooling of effects across regions. Baselines and
  regional effects are integrated out exactly, so sampling stays low-dimensional.
- `decompose()`: outcome split into baseline, each control and each channel.

### Added: inference
- Mixture proposals built from every distinct posterior mode found.
- Tempered sequential Monte Carlo fallback when importance sampling fails its gate
  (`escalate="smc"`, the default); `GateResult.method`, `.modes` and `.passed`.

### Added: planning and forecasting
- `forecast`, `future_frame` and `scenarios`: play spend plans forward period by period,
  flighting included, with paired comparisons between plans.
- `plan_stability`, `indistinguishable_channels`, and `optimize_budget(bagging=n)` for plans
  that do not swing on noise between channels the posterior cannot rank.
- `Loop`: the learning loop. Each cycle refreshes on new periods and experiment results,
  scores the last forecast, recommends the lift test worth the most to the plan, and adds
  a small budget-neutral exploration pulse between the channels the model can least tell
  apart. `pycausalsim.futures.compare_loops` grades it against known truth.

### Added: causal structure
- `discover_structure`: the PC algorithm with partial-correlation tests, background tiers and
  forbidden edges, after removing trend and season.
- `MarketingGraph.adjustment_set`, `identification` (back-door criterion on the declared graph)
  and `check_against_data` (declared relations against discovered ones).

### Added: production
- `MMM.save` / `MMM.load`: one zip of JSON, CSV and NumPy arrays; no pickles.
- `papilon.io`: `validate_frame`, `read_sql`, `from_snowflake`, `from_bigquery`, `long_to_wide`.
- `papilon.tracking.log_to_mlflow`.
- `monitor(new_data)`: coverage, standardized error and spend outside support on new periods.
- `papilon.report`: charts and a self-contained HTML report.
- AI tools `plan_stability` and `forecast`, also over the Model Context Protocol.
- CI on three operating systems, a documentation site, an API snapshot test, a deprecation
  policy, and MAINTAINERS.md with a continuity and succession plan.
- Optional extras: `mlflow`, `snowflake`, `bigquery`, `sql`, `all`.
- `make_synthetic_geo_mmm` for testing regional models.

### Added: chat and agents
- `papilon.chat.Chat`: ask a fitted model questions in plain English. A tool-use loop over
  `ToolBox` with pluggable language models: the built-in `OfflineAgent` (no key, no network,
  deterministic), `AnthropicLLM` and `OpenAILLM` (any chat completions API with function
  calling, Ollama and other local servers included). Standard library only.
- Agent tasks (`TASKS`, `Chat.run_task`): `overview`, `audit` (fit, cautions, backtest) and
  `plan_quarter` (overview, plan, stability, lift test to run first, forecast under the plan).
- `check_grounding`: every number in a reply is traced to a tool result or the question;
  numbers it cannot trace are listed in `Reply.grounding["unsupported"]`.
- Approval for tools that change the model (`ToolBox.mutating`): `confirm=` callback, or
  `Reply.pending` with `Chat.approve()` / `Chat.decline()`. A step cap (`max_steps`).
- `python -m papilon.chat`: chat in a terminal, or run one task with `--task`.
- The `optimize_budget` tool result includes the `total` the plan was built for.

### Changed
- `GateResult` gains `carryover`, `saturation`, `time_varying`, `method`, `modes`, `passed`.
- `posterior_curves()` adds `kernel` and `saturation`; `beta` is the effect as of the last period.
- `parameters()` returns more columns when the model uses the new families.
- Posterior draws differ from 0.5 for the same seed (the proposal is now a mixture); estimates
  agree within their ranges.

### Deprecated
- `infer_causal_structure` (pairwise screen) in favor of `discover_structure`; removal in 2.0.

## 0.5.0 (2026-11-11)

### Added
- `MarketingGraph`: a typed knowledge graph of the brand (channels with funnel stage,
  drivers, events, experiments; `drives`, `sets_spend`, `mediates`, `belongs_to`,
  `measured_by`). It compiles to model settings (`model_kwargs()`, `build_model()`,
  `carryover_candidates()`), audits the setup (`audit()` names every channel that
  depends on a declared driver with no data, and every mediated effect), answers
  "what else moves?" (`what_moves()`), holds unconfirmed edges apart (`propose()`,
  `confirm()`), and exports to plain data, JSON-LD and prose. The same graph feeds
  `pycausalsim.futures.worlds_from_graph`.
- S-shaped saturation: `MMM(s_curve=[...])` fits a Hill shape for those channels, and
  `compare_models()` chooses between concave and S-shaped curves by Bayes factor, the
  way `compare_carryover()` chooses carryover. `posterior_curves()` carries `shape`.
- `MMM.self_check()`: refits the same settings to simulated copies of the brand with
  known returns and reports interval coverage, bias and whether the default plan made
  or lost money. `confounded={channel: strength}` shows what an unmeasured driver
  would do to the estimates.
- `MMM.value_of_lift_test()`: ranks channels by the expected gain to the budget plan
  from testing each, by reweighting posterior draws on simulated test results.
- `MMM.backtest(holdout)`: refit without the last periods and forecast them, with a
  naive forecast for comparison.
- `papilon.ai`: `brief()` (facts and rule-based cautions as plain data), `ToolBox`
  (the model as tools with JSON schemas in the layouts chat model APIs accept, results
  carrying their caveats) and `SYSTEM_PROMPT`. No language model is called and no
  data leaves the machine.
- `python -m papilon.mcp_server`: the same tools over the Model Context Protocol
  (optional extra `papilon[mcp]`).
- `MMM.roas_draws()`: per-draw ROAS, marginal ROAS and share of sales.

### Changed
- The posterior is evaluated for whole batches of draws at once. Importance sampling,
  the Hessian, `get_roi()` and `contributions()` are vectorized; a two-family
  comparison on the bundled data takes about half the time. Log evidence matches
  0.4.1 to three decimals; Monte Carlo draws differ slightly.
- `GateResult` gains `s_curve`.
- Every source file carries the Apache 2.0 header, checked by a test. Added
  `TRADEMARKS.md`, `GOVERNANCE.md`, `CONTRIBUTING.md` (contributions under Apache 2.0
  with DCO sign-off), `CODE_OF_CONDUCT.md` and `CITATION.cff`.

## 0.4.1 (2026-11-07)

### Fixed
- Display, and any channel with a small share of spend, was overrated. Every channel
  had the same half-normal prior (scale 0.5) on its effect in units of mean sales,
  which for a channel spending little implied a prior return on spend of roughly 4 to
  10. The prior is now set on the ROAS scale for each channel: a half-normal with
  scale `roas_prior_scale` (default 2.0, prior median about 1.35) on its return at
  typical spend. On the 120-brand benchmark, display's average overstatement fell
  from +0.49 to +0.21 on standard brands and roughly halved in every other setting;
  paid search's fell from +0.72 to +0.26. Interval coverage held or improved
  (display 90% to 95%). The default plan lost money for 2% of standard brands
  instead of 7%, and for 37% instead of 45% when launches were hidden, while
  capturing a similar share of the available gain (43% vs 46% on standard brands).

### Added
- `MMM(roas_prior_scale=...)`: one number or a dict by channel (channels left out
  keep 2.0). `None` restores the 0.4.0 prior.

### Changed
- `benchmarks/recovery.py` spells out each plan rule's objective and caps, so rules
  such as `mean` no longer inherit the 0.4 defaults.

## 0.4.0 (2026-11-06)

### Changed
- `optimize_budget()` defaults to `objective="quantile"` (maximize the 10th percentile
  of the gain over the current mix) and `max_change=0.5` (each channel within 50% of
  current spend). On 120 simulated brands the 0.3 rule (maximize expected sales, 0 to
  3x history) captured 32% of the best possible gain and lost money for 33% of
  standard brands; the new default captured 46% and lost money for 7%. When launches
  were hidden from the model, uncapped rules lost money on average and every capped
  rule, including this one, did not. `objective="mean", max_change=None` restores 0.3 behavior.
- Fits are about 11 times faster: prior log densities are computed in closed form
  instead of through `scipy.stats`, whose per-call overhead was about 87% of fit time.
  Results match to floating point, so Monte Carlo draws can differ slightly from 0.3.

### Added
- `optimize_budget(support=...)`: flags (or with `"limit"` caps) channels planned
  above the 95th percentile of their sustained historical spend. Plans carry
  `attrs["summary"]` with the expected gain, its 90% interval and the probability of
  beating the current mix; the result has an `outside_support` column.
- `MMM(roi_priors={channel: (mean, sd)})` to calibrate channel returns to lift tests
  or geo experiments.
- `MMM(alpha_prior=...)` for the carryover prior, globally or by channel.
- `MMM.evaluate_plan()` and `MMM.posterior_curves()`, the hand-off to simulators such
  as `pycausalsim.futures.media_plan_scm`.
- `GateResult.pareto_k`, the PSIS tail diagnostic for the importance weights.
- `benchmarks/recovery.py` and `benchmarks/summarize.py`.

## 0.3.0 (unreleased)

### Added
- `papilon.MMM`: a Bayesian marketing mix model fit by gated importance sampling,
  with an effective-sample-size gate.
  - Geometric and delayed adstock, Hill saturation, positive channel effects.
  - Baseline, trend, yearly seasonality and controls integrated out in closed form.
  - An effective-sample-size gate that accepts, refines or escalates the proposal.
  - `compare_carryover()` to choose carryover shapes by Bayes factor.
  - `get_roi()`, `parameters()`, `contributions()`, `response_curve()` and
    `optimize_budget()`.
- `papilon.make_synthetic_mmm()`: weekly marketing data with a known ground truth.
- A test suite (`tests/`) and a quickstart example (`examples/mmm_quickstart.py`).

### Changed
- License changed from a proprietary license to the Apache License, Version 2.0.
- README rewritten to describe only released functionality; planned work moved
  to a Roadmap section.
- Package metadata fixed (version, license, classifiers, dependencies).

### Restored
- The 0.2.0 modules (entropy, energy, states, relationships, causal, simulation,
  optimizer, topology), which were published on PyPI but had been removed from
  the repository.

## 0.2.0 (2025-04-20)

- First public release on PyPI: entropy and energy measures, microstate counting,
  KDE scenario simulation, relationship analysis, a dependency screen
  (`infer_causal_structure`) and grid-search optimization.
