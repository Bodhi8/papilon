# When a channel works through branded search

TV, online video and other upper-funnel media raise branded searches, and branded
searches raise sales. That makes branded search volume two things at once: a
mediator for TV (part of TV's effect runs through it) and a confounder for paid
search (search budgets rise with the searches they bid on).

A single model has to put search volume in or leave it out, and either way one
channel comes out wrong:

- **In, as a control.** Paid search is read correctly against demand it did not
  create, but the model holds search volume at its observed level when it asks what
  TV did. The part of TV's effect that runs through search disappears, and TV looks
  smaller than it is.
- **Out.** TV keeps its full effect, but paid search takes credit for searches that
  would have happened anyway.

`MediatedMMM` fits two linked models instead: one for search volume, driven by the
channels that raise it, and one for sales, with every channel and search volume as
a control. TV's total effect is read as `do(tv = 0)`: its direct effect, plus the
drop in search volume it caused, carried through to sales. The two models are
fitted separately and their posterior draws are paired, which is exact here: search
volume is observed, so the two equations share no parameters.

## Fitting it

```python
from papilon import MediatedMMM, make_synthetic_mediated_mmm

df, truth = make_synthetic_mediated_mmm()      # TV works partly through branded search
m = MediatedMMM(df, target="sales", media=["tv", "paid_social", "paid_search"], date_col="date",
                mediator="branded_search", mediator_media=["tv"]).fit()

print(m.summary())
m.effects()          # direct, indirect, total with a 90% interval, share through search
m.get_roi()          # total return per channel, split into direct and indirect
```

```text
tv: total 9,814 (90% 7,848 to 12,169); 45% runs through branded_search. A single model
with branded_search as a control reports 5,409.
```

The true total in that world is 8,199, inside the interval. `mediator_media` lists
the channels that drive search volume. Channels whose spend follows search volume,
such as paid search, go in `media` only.

From a knowledge graph, declare the mediator once and the audit and the model
follow from it:

```python
from papilon import MarketingGraph

g = (MarketingGraph("sales")
     .channel("tv", stage="upper").channel("paid_social", stage="mid").channel("paid_search")
     .mediator("branded_search", sources=["tv"], column="branded_search", confounds=["paid_search"]))

g.audit(df)                       # blocked_mediator: a single model understates tv
g.identification()                # paid_search must adjust for branded_search
m = g.build_mediated_model(df, "date").fit()
```

## How well it does

`benchmarks/mediation.py` fits 20 simulated brands where 47% of TV's effect runs
through branded search, on average, and paid search spend follows search volume.

| Measure | Result |
|---|---|
| 90% interval for TV's total effect holds the truth | 18 of 20 worlds |
| TV's total effect, estimate over truth (mean) | 1.12 |
| Single model with search volume as a control, over truth | 0.61 |
| 90% interval for TV's lift to search volume holds the truth | 14 of 20 worlds |
| Paid search ROAS: truth / with search volume / without it | 0.79 / 1.31 / 2.13 |

Two results there are weaknesses, not strengths. The interval on TV's lift to search
volume is too narrow: shocks to search interest carry over from week to week, and
the model treats each week's noise as independent. The total effect's interval is
still close to its stated 90% because most of its width comes from the sales model.
And paid search remains overstated even with search volume as a control, because
its spend moves almost in step with search volume and the data cannot separate the
two well. A lift test on paid search is the fix for that, not this model.

## What it assumes

- **Other spend stays as it ran.** A channel's effect is measured with every other
  channel's spend held as it ran, as in `MMM`. If paid search bids on every branded
  query, cutting TV would also cut that spend; that further path is not included.
- **Search volume's effect on sales is linear** and immediate, and the sales model
  needs search volume's own confounders (season, promotions, demand shocks) in it,
  the same requirement any control has.
- **One mediator, national data.** Geo models still declare and audit mediated
  effects without estimating them.
- **The mediator is measured.** Google's query volume data works if you have access
  to it. Otherwise, branded impressions from Search Console are a usable stand-in,
  since a brand ranks first for its own name; see [Google data](google-data.md).

Google's Meridian addresses the same problem with its full-funnel option, a
two-stage model with branded query volume as the brand equity variable.
