# Customers, choices and new products

These models answer questions a marketing mix model cannot: what a customer is worth, which
products compete, and how fast a new one spreads. Each returns ranges and
works without the marketing mix model.

## Lifetime value

```python
rfm = pp.rfm_summary(orders, "customer", "date", "amount")     # repeat purchases, recency, age, spend
buying = pp.BGNBD().fit(rfm)                                    # or pp.ParetoNBD()
spend = pp.GammaGamma().fit(rfm)

buying.probability_alive(rfm)
pp.customer_lifetime_value(buying, rfm, periods=52, spend=spend, margin=0.3, discount=0.002)
```

`BGNBD` lets customers leave only after a purchase; `ParetoNBD` lets them leave at any moment.
`GammaGamma` assumes spend per order is unrelated to how often a customer buys, so check that
correlation first. For subscriptions, use the counts still active at each renewal:

```python
sub = pp.ShiftedBetaGeometric().fit([1000, 869, 743, 653, 593])
sub.survival(12)
sub.lifetime_value(margin=20, discount=0.01, renewals=2)
```

Lifetime value turns a marketing mix model of new customers into profit: pass it as `margins` in
`optimize_portfolio`.

## Choice between products

```python
m = pp.ChoiceModel(df, "visit", "product", "bought", ["price", "display"]).fit()
m.shares(new_prices)
m.elasticities("price")          # own and cross
m.willingness_to_pay("price")
```

`nests={"premium": ["a", "b"]}` lets some products compete more closely. `random=["price"]` lets
buyers differ in what they value; add `person_col` when buyers choose more than once. If prices
were set in response to demand, the price effect is biased: use experiments or prices that
moved for other reasons. `maxdiff_scores` scores best-worst survey tasks.

## New products

```python
b = pp.BassDiffusion().fit(new_customers_per_month)
b.summary()          # market size, the two adoption rates, the peak
b.forecast(12)
```

Before sales peak, the data says little about the final market size. Pass
`market_prior=(median, spread)` when you have outside knowledge of it.
