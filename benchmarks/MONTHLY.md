# Monthly Papilon benchmark

Each month the leaderboard entries are scored on simulated brands with known returns: the
leaderboard's fixed brands, fresh brands drawn from a new seed after the code is fixed, and
the month's stress scenario. Run by `.github/workflows/monthly-benchmark.yml`; method in
`benchmarks/monthly.py`.

Latest run: 2027-01 (Papilon 1.4.0, PyCausalSim 0.7.0, 16 brands per track, fresh seed 1032575819, commit `428d68d`).

## Papilon defaults over time

| Month | Set | Track | 90% range holds the truth | Plans that lost money | Best gain captured |
|---|---|---|---|---|---|
| 2026-12 | fixed | standard | 98% | 0% | 49% |
| 2026-12 | fixed | hard | 70% | 31% | 28% |
| 2026-12 | fixed | s_curve | 55% | 6% | 38% |
| 2026-12 | fresh | standard | 98% | 0% | 30% |
| 2026-12 | fresh | hard | 69% | 38% | 24% |
| 2026-12 | fresh | s_curve | 39% | 0% | 27% |
| 2026-12 | scenario | competitor | 91% | 25% | 28% |
| 2027-01 | fixed | standard | 94% | 0% | 47% |
| 2027-01 | fixed | hard | 83% | 31% | 38% |
| 2027-01 | fixed | s_curve | 81% | 0% | 37% |
| 2027-01 | fresh | standard | 94% | 12% | 37% |
| 2027-01 | fresh | hard | 91% | 31% | 11% |
| 2027-01 | fresh | s_curve | 88% | 0% | 33% |
| 2027-01 | scenario | competitor | 86% | 25% | 32% |

## All entries, 2027-01

### fixed: standard

Search spend follows demand.

| Entry | 90% range holds the truth | ROAS error | Bias | Best gain captured | Plans that lost money |
|---|---|---|---|---|---|
| Papilon 1.0, curve shape chosen | 94% | 0.33 | +0.07 | 48% | 6% |
| Papilon 1.0, defaults | 94% | 0.34 | +0.10 | 47% | 0% |
| Least squares, fixed adstock | 45% | 0.66 | -0.33 | -24% | 50% |

### fixed: hard

Unobserved launches, creative wear-out.

| Entry | 90% range holds the truth | ROAS error | Bias | Best gain captured | Plans that lost money |
|---|---|---|---|---|---|
| Papilon 1.0, curve shape chosen | 81% | 0.53 | +0.32 | 38% | 25% |
| Papilon 1.0, defaults | 83% | 0.53 | +0.33 | 38% | 31% |
| Least squares, fixed adstock | 42% | 0.98 | +0.34 | -24% | 44% |

### fixed: s_curve

S-shaped response curves.

| Entry | 90% range holds the truth | ROAS error | Bias | Best gain captured | Plans that lost money |
|---|---|---|---|---|---|
| Papilon 1.0, defaults | 81% | 0.51 | +0.42 | 37% | 0% |
| Papilon 1.0, curve shape chosen | 81% | 0.52 | +0.43 | 36% | 0% |
| Least squares, fixed adstock | 64% | 0.70 | +0.25 | 4% | 50% |

### fresh: standard

Search spend follows demand.

| Entry | 90% range holds the truth | ROAS error | Bias | Best gain captured | Plans that lost money |
|---|---|---|---|---|---|
| Papilon 1.0, curve shape chosen | 94% | 0.36 | +0.09 | 40% | 6% |
| Papilon 1.0, defaults | 94% | 0.37 | +0.10 | 37% | 12% |
| Least squares, fixed adstock | 53% | 0.71 | -0.46 | -81% | 69% |

### fresh: hard

Unobserved launches, creative wear-out.

| Entry | 90% range holds the truth | ROAS error | Bias | Best gain captured | Plans that lost money |
|---|---|---|---|---|---|
| Papilon 1.0, defaults | 91% | 0.51 | +0.28 | 11% | 31% |
| Papilon 1.0, curve shape chosen | 89% | 0.52 | +0.27 | 10% | 38% |
| Least squares, fixed adstock | 47% | 1.01 | +0.36 | -34% | 56% |

### fresh: s_curve

S-shaped response curves.

| Entry | 90% range holds the truth | ROAS error | Bias | Best gain captured | Plans that lost money |
|---|---|---|---|---|---|
| Papilon 1.0, defaults | 88% | 0.46 | +0.40 | 33% | 0% |
| Papilon 1.0, curve shape chosen | 84% | 0.45 | +0.40 | 33% | 0% |
| Least squares, fixed adstock | 61% | 0.74 | +0.11 | 9% | 38% |

### scenario: competitor

Unobserved competitor campaigns depress demand while the brand raises display spend.

| Entry | 90% range holds the truth | ROAS error | Bias | Best gain captured | Plans that lost money |
|---|---|---|---|---|---|
| Papilon 1.0, defaults | 86% | 0.53 | -0.05 | 32% | 25% |
| Papilon 1.0, curve shape chosen | 89% | 0.51 | -0.06 | 29% | 25% |
| Least squares, fixed adstock | 33% | 0.99 | -0.80 | -31% | 50% |

Simulated brands are kinder than real data in ways the generator does not capture. A good
score here is necessary, not sufficient.
