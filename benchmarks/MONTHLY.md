# Monthly Papilon benchmark

Each month the leaderboard entries are scored on simulated brands with known returns: the
leaderboard's fixed brands, fresh brands drawn from a new seed after the code is fixed, and
the month's stress scenario. Run by `.github/workflows/monthly-benchmark.yml`; method in
`benchmarks/monthly.py`.

Latest run: 2026-12 (Papilon 1.1.0, PyCausalSim 0.7.0, 16 brands per track, fresh seed 691648466, commit `84148f4`).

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

## All entries, 2026-12

### fixed: standard

Search spend follows demand.

| Entry | 90% range holds the truth | ROAS error | Bias | Best gain captured | Plans that lost money |
|---|---|---|---|---|---|
| Papilon 1.0, defaults | 98% | 0.32 | +0.13 | 49% | 0% |
| Papilon 1.0, curve shape chosen | 95% | 0.32 | +0.12 | 46% | 0% |
| Least squares, fixed adstock | 45% | 0.66 | -0.33 | -24% | 50% |

### fixed: hard

Unobserved launches, creative wear-out.

| Entry | 90% range holds the truth | ROAS error | Bias | Best gain captured | Plans that lost money |
|---|---|---|---|---|---|
| Papilon 1.0, curve shape chosen | 83% | 0.53 | +0.32 | 36% | 25% |
| Papilon 1.0, defaults | 70% | 0.92 | +0.82 | 28% | 31% |
| Least squares, fixed adstock | 42% | 0.98 | +0.34 | -24% | 44% |

### fixed: s_curve

S-shaped response curves.

| Entry | 90% range holds the truth | ROAS error | Bias | Best gain captured | Plans that lost money |
|---|---|---|---|---|---|
| Papilon 1.0, defaults | 55% | 0.79 | +0.78 | 38% | 6% |
| Papilon 1.0, curve shape chosen | 84% | 0.50 | +0.41 | 36% | 0% |
| Least squares, fixed adstock | 64% | 0.70 | +0.25 | 4% | 50% |

### fresh: standard

Search spend follows demand.

| Entry | 90% range holds the truth | ROAS error | Bias | Best gain captured | Plans that lost money |
|---|---|---|---|---|---|
| Papilon 1.0, defaults | 98% | 0.38 | +0.23 | 30% | 0% |
| Papilon 1.0, curve shape chosen | 92% | 0.40 | +0.14 | 29% | 0% |
| Least squares, fixed adstock | 58% | 0.56 | -0.16 | -102% | 69% |

### fresh: hard

Unobserved launches, creative wear-out.

| Entry | 90% range holds the truth | ROAS error | Bias | Best gain captured | Plans that lost money |
|---|---|---|---|---|---|
| Papilon 1.0, defaults | 69% | 0.89 | +0.82 | 24% | 38% |
| Papilon 1.0, curve shape chosen | 83% | 0.50 | +0.25 | 23% | 31% |
| Least squares, fixed adstock | 39% | 0.99 | +0.31 | -86% | 75% |

### fresh: s_curve

S-shaped response curves.

| Entry | 90% range holds the truth | ROAS error | Bias | Best gain captured | Plans that lost money |
|---|---|---|---|---|---|
| Papilon 1.0, curve shape chosen | 92% | 0.42 | +0.34 | 36% | 0% |
| Papilon 1.0, defaults | 39% | 0.89 | +0.89 | 27% | 0% |
| Least squares, fixed adstock | 59% | 0.88 | +0.57 | -6% | 62% |

### scenario: competitor

Unobserved competitor campaigns depress demand while the brand raises display spend.

| Entry | 90% range holds the truth | ROAS error | Bias | Best gain captured | Plans that lost money |
|---|---|---|---|---|---|
| Papilon 1.0, curve shape chosen | 89% | 0.44 | -0.05 | 29% | 31% |
| Papilon 1.0, defaults | 91% | 0.48 | +0.01 | 28% | 25% |
| Least squares, fixed adstock | 38% | 0.99 | -0.71 | -100% | 81% |

Simulated brands are kinder than real data in ways the generator does not capture. A good
score here is necessary, not sufficient.
