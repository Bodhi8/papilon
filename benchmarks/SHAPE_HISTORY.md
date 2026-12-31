# How much history choosing the curve shape needs

60 simulated brands per track, fitted on their most recent 80, 104 and 156 weeks. Each cell reads:
concave curves, then the curve shape chosen by the data. The brackets hold a 90% bootstrap interval
for the change in coverage, in points, resampling brands. Method and rerun command:
`benchmarks/shape_history.py`.

| Track | Weeks | 90% range holds the truth | ROAS error | Best gain captured | Plans that lost money | S-curve picked |
|---|---|---|---|---|---|---|
| standard | 80 | 91% to 85% [-10, -4] | 0.41 to 0.43 | 29% to 25% | 8 to 8 of 60 | 27 of 60 |
| standard | 104 | 93% to 89% [-7, -2] | 0.37 to 0.38 | 31% to 32% | 6 to 5 of 60 | 18 of 60 |
| standard | 156 | 96% to 96% [-2, +2] | 0.32 to 0.31 | 45% to 42% | 0 to 1 of 60 | 8 of 60 |
| hard | 80 | 89% to 88% [-5, +1] | 0.57 to 0.48 | 25% to 24% | 10 to 13 of 60 | 46 of 60 |
| hard | 104 | 83% to 87% [+0, +8] | 0.65 to 0.49 | 21% to 24% | 14 to 17 of 60 | 40 of 60 |
| hard | 156 | 72% to 85% [+9, +17] | 0.89 to 0.54 | 8% to 15% | 23 to 22 of 60 | 44 of 60 |
| s_curve | 80 | 80% to 92% [+8, +17] | 0.53 to 0.37 | 26% to 27% | 4 to 5 of 60 | 56 of 60 |
| s_curve | 104 | 74% to 94% [+16, +25] | 0.52 to 0.34 | 27% to 29% | 1 to 4 of 60 | 54 of 60 |
| s_curve | 156 | 54% to 88% [+29, +39] | 0.77 to 0.44 | 32% to 36% | 2 to 0 of 60 | 50 of 60 |

No standard brand has an S-curve, so every one picked on that track is a mistake. The mistakes are
common on 80 and 104 weeks and make the ranges too narrow. On S-curve brands the returns are more
accurate with the shape chosen at every length, but plans that lose money do not become rarer until
156 weeks. That is why `compare_carryover` chooses the shape by default only from three years of data.

Lengths between 104 and 156 weeks were not tested, so the point where the choice starts to pay could be
lower than the rule. Daily and monthly data and regional models were not tested either.
