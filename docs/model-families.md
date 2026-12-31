# Model families

Each channel's response has three parts: how spend carries over into later periods,
how the carried-over spend saturates, and whether the effect is constant. Each part has
several forms, and `compare_models` lets the data choose between them by marginal
likelihood. `compare_carryover` is the shortcut for the most common comparison, described
[below](#choosing-the-curve-shape).

| Part | Form | Parameters | Use when |
|---|---|---|---|
| Carryover | `geometric` (default) | retention | the effect peaks in the period of spend |
| | `delayed` | retention, peak lag | the effect peaks some periods later (video, brand) |
| | `weibull` | shape, scale | the lag shape is unknown; covers both of the above and long tails |
| | `weibull_cdf` | shape, scale | the effect never rises after the first period but its decay speeds up or slows down |
| | `binomial` | retention | the effect dies out completely by the last lag |
| | `none` | none | the effect ends in the period of spend |
| Saturation | `hill` (default) | half-saturation | returns diminish from the first dollar |
| | `s_curve` | half-saturation, shape | a channel needs a threshold of spend before it works |
| | `logistic` | scale | returns flatten more sharply than the Hill curve |
| | `tanh` | scale | returns flatten sharply and stop at a ceiling |
| | `log` | scale | returns keep rising slowly, with no ceiling |
| | `root` | power | a constant percentage gain for each percentage of spend |
| | `none` | none | spend stays in a narrow range where the response is a straight line |
| Change over time | `time_varying` | 2 slow terms | creative wears out, platforms change |
| | `changepoints` | one step per date | the effect changed on a known date: a new agency, a relaunch |

```python
model = pp.MMM(df, "sales", media, "date", controls=controls,
               carryover={"online_video": "weibull"}, saturation={"display": "logistic"},
               time_varying=["online_video"])

model.compare_models({
    "baseline":   {"delayed": ["online_video"]},
    "weibull":    {"weibull": ["online_video"]},
    "s_curves":   {"delayed": ["online_video"], "s_curve": ["paid_social", "online_video"]},
    "wears_out":  {"delayed": ["online_video"], "time_varying": ["online_video"]},
})
```

**Time-varying effects** multiply a channel's effect by a slow curve over the window.
Plans and forecasts use the effect as of the last period. A fading effect is only
identifiable when the channel's spend varies: a near-constant effect that fades looks
the same as a downward trend in the baseline. Estimates are shrunk toward no change, so
a large decline shows up as a smaller one; read `effect_change` as direction and rough
size.

**Baseline drift** (`baseline_drift=3`) adds slow terms to the baseline for demand that
moves in ways a straight trend and fixed seasonality cannot.

**Noise that carries over.** By default each period's unexplained sales are treated as unrelated to
the last period's. Demand the model never sees usually lasts for weeks, and then the default ranges come out
too narrow. `noise="ar1"` measures how much of the noise carries into the next period and allows for it:

```python
model = pp.MMM(df, "sales", media, "date", noise="ar1").fit()
model.noise_autocorrelation      # share of each period's noise passed on to the next
```

Use it when `fit_metrics()["residual_autocorrelation"]` is above about 0.3. On 100 simulated brands whose
budgets follow unseen demand, a national model gave these results for one channel's return on ad spend:

| | Median error, independent | Median error, `ar1` | 90% range held the truth, independent | 90% range held the truth, `ar1` |
|---|---|---|---|---|
| No lift test | 38.8% | 28.8% | 57 of 100 | 75 of 100 |
| Six-week stop in 6 of 30 regions | 11.3% | 11.4% | 76 of 100 | 86 of 100 |

The ranges are still somewhat narrow, because spend that follows demand also biases the estimate. A lift
test removes most of that bias; this setting does not. `python -m benchmarks.noise 100` reproduces the
table. On the 60 standard brands in `benchmarks/recovery.py`, where little noise carries over, returns
and ranges barely change: ranges held the truth 96% of the time by default and 97% with `ar1`. On its 60 hard
brands the figures are 72% and 76%. Fits took about 1.5 times as long there. The carryover is estimated
once and then treated as known. `GeoMMM` does not have this setting yet.

**Reach and frequency.** For channels bought on reach (connected TV, YouTube), pass
`reach_frequency={"ctv": ("ctv_reach", "ctv_frequency")}`. The input becomes reach
times an S-shaped curve in frequency, and `parameters()` reports `optimal_frequency`,
the frequency that buys the most response per impression. Spend still defines the
channel's return.

**Organic channels.** `organic=["email_sends"]` models unpaid activity with carryover and
saturation. It appears in `contributions()` and `decompose()` and is left out of returns
and budget plans.

**Controls** (price, promotions, distribution) are linear terms whose contributions
`decompose()` reports separately.

**Changepoints.** `changepoints={"tv": ["2026-03-02"]}` lets a channel's effect step up or down
on dates you name. `compare_models` can weigh a step against a slow drift or no change.
Plans and forecasts use the effect after the last step.

**Effects that multiply.** `link="log"` models the logarithm of the outcome: media lifts sales
by a percentage of whatever demand there is, so a campaign in peak season is worth more.
A channel's contribution is then what sales would lose without it, and contributions do not
add up to the total, because channels build on each other. The scenario planner and
`posterior_curves` need effects that add.

**Order.** `saturate_first=["tv"]` applies saturation to each period's spend before carryover,
for channels bought in bursts where each burst saturates on its own.

**Holidays and events.** `events=papilon.holidays(start, end, names=["black_friday"], before=1)`
adds a separate effect for each named event and reports it in `decompose()`. The United States
retail calendar is built in; other countries use the optional `holidays` package. Any
`{"name": [dates]}` works. Each event, and each period before or after it, costs a parameter.

**Saturation priors.** `saturation_prior={"tv": (1.5, 0.3)}` says half-saturation sits near 1.5
times average spend, give or take 30%. Use it when a platform study or an earlier model
knows the curve better than this data does.

## Choosing the curve shape

With at least 156 periods that span three years, `compare_carryover` fits every carryover family
twice, with concave and with S-shaped curves, and the Bayes factor picks among all of them. With
less data it compares carryover only and keeps the curves the model was given.

The limit comes from 60 simulated brands per track, fitted on 80, 104 and 156 weeks. At 80 and 104
weeks the comparison often picked S-curves for brands that had none, and the 90% ranges on those
brands held the truth 85% and 89% of the time instead of 91% and 93%. At 156 weeks that cost was
gone, and coverage on brands that do have S-curves rose from 54% to 88%.
[The full table](https://github.com/Bodhi8/papilon/blob/main/benchmarks/SHAPE_HISTORY.md) has the
other measures. Lengths between 104 and 156 weeks were not tested.

```python
model.compare_carryover(candidates)                    # three-year rule
model.compare_carryover(candidates, shape="keep")      # carryover only, as in 1.3
model.compare_carryover(candidates, shape="choose")    # choose the curve on any length of data
```

Channels with a curve you set yourself, and reach and frequency channels, keep it. Regional models
keep their curves unless you pass `shape="choose"`, because the rule was tested on national models.
Fitting takes about three times as long when the shape is chosen.
