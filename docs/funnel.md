# Funnels and campaigns

## Effects that travel through a funnel

Television may sell little directly but raise branded search or site visits, which then
sell. A model with branded search as a control takes that share away from television.
A model without it cannot show the path. `FunnelMMM` fits one model for each step and one
for the outcome, then adds the paths up.

```python
f = pp.FunnelMMM(df, "sales", ["tv", "search", "social"], "date", controls=["demand"],
                 through={"brand_searches": ["tv", "social"]}).fit()

f.get_roi()       # direct, indirect and total return per channel, with ranges
f.paths()         # each channel's return through each step
f.step_values()   # sales per extra branded search
```

Steps are unpaid measures. The indirect share is causal only if nothing left out moves both
the step and the outcome: a surge in demand raises branded search and sales together, so
include a demand control when you have one.

## Campaigns inside a channel

A weekly model cannot support a separate curve for every campaign. `split_channel` starts
each campaign at its channel's return and moves it only as far as its timing supports.

```python
pp.split_channel(model, "search", campaigns)   # one column of spend per campaign
```

`learned` shows how much the data said: near zero means the split is the channel average.
