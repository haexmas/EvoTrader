# Signal-strength and cost sensitivity

## Protocol

The grid has three signal processes (`trend`, `mean_reversion`,
`volatility_gated`) at signal strengths `S = 0, 0.5, 1, 2`, plus an explicit
independent-return null at `S = 0`. Each is tested at cost multipliers
`C = 0, 1, 5`, for 39 cells total. Signal strength multiplies predictable
drift while keeping each scenario's noise variance fixed. Cost multipliers
scale half-spread and commission together; `C = 0` is frictionless.
At `C = 1`, the half-spread is `0.000035` of price and commission is `0.00003`
per order.

Each cell has 20 independently seeded training models and 20 independent test
paths per model. The same seed paths and CMA-ES random stream are reused across
signal strengths and cost multipliers for paired comparisons. CMA-ES uses 12
generations and population 16. Ridge and CMA fitness use only labels whose
execution opens remain within the training cutoff. Each test segment starts
flat after feature warm-up and charges a terminal close if still in a position.

The intervals below are deterministic 95% percentile bootstrap intervals over
training-seed cluster means; each cluster mean averages its 20 test paths. No
bar-level p-values are used. Returns are cumulative log-return approximations
after relative transaction costs, not compounded simple returns.

## Base-cost results (`C = 1`)

| Process | S | Direction corr. | Evolved net | Fixed net | Paired delta, 95% CI | Train clusters where evolved wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Trend | 0 | −0.001 | −3.32% | −3.50% | +0.18% [−0.05, +0.43] | 11/20 |
| Trend | 0.5 | +0.131 | +10.42% | +10.42% | −0.00% [−0.18, +0.17] | 12/20 |
| Trend | 1 | +0.295 | +29.92% | +29.89% | +0.03% [−0.19, +0.24] | 10/20 |
| Trend | 2 | +0.560 | +77.77% | +76.77% | +1.00% [+0.51, +1.54] | 18/20 |
| Mean reversion | 0 | −0.000 | −3.03% | −3.48% | +0.46% [+0.23, +0.68] | 16/20 |
| Mean reversion | 0.5 | +0.222 | +17.37% | +16.65% | +0.72% [+0.47, +0.98] | 18/20 |
| Mean reversion | 1 | +0.408 | +33.97% | +31.75% | +2.21% [+1.92, +2.51] | 20/20 |
| Mean reversion | 2 | +0.635 | +60.13% | +56.52% | +3.60% [+3.45, +3.76] | 20/20 |
| Volatility-gated | 0 | +0.001 | −3.02% | −3.31% | +0.29% [+0.07, +0.53] | 12/20 |
| Volatility-gated | 0.5 | +0.042 | +2.55% | +2.49% | +0.06% [−0.22, +0.29] | 12/20 |
| Volatility-gated | 1 | +0.138 | +14.04% | +13.96% | +0.08% [−0.18, +0.36] | 11/20 |
| Volatility-gated | 2 | +0.341 | +40.80% | +40.71% | +0.09% [−0.06, +0.22] | 15/20 |
| Null | 0 | +0.001 | −4.06% | −4.50% | +0.43% [+0.20, +0.67] | 14/20 |

## Cost stress (`C = 5`, signal strength `S = 1`)

| Process | Evolved net | Fixed net | Paired delta, 95% CI | Mean turnover, evolved / fixed |
| --- | ---: | ---: | ---: | ---: |
| Trend | +26.83% | +25.91% | +0.92% [+0.42, +1.55] | 120 / 153 |
| Mean reversion | +16.45% | +13.14% | +3.31% [+3.08, +3.55] | 599 / 716 |
| Volatility-gated | +9.67% | +7.46% | +2.21% [+1.32, +3.15] | 170 / 250 |
| Null | −17.51% | −22.49% | +4.98% [+4.18, +5.63] | 538 / 692 |

For the null process, none of the 20 trained models had a positive lower bound
on the two-sided 95% test-path bootstrap interval at any cost multiplier. With
only 20 training clusters, this is a coarse false-positive diagnostic, not a
precise estimate of a 5% error rate.

## Interpretation

The direction core's correlation rises with predictable drift strength in the
trend and mean-reversion processes. It stays near zero at `S = 0`. Volatility-
gated direction quality is strongest in active blocks and close to zero in
inactive blocks. At high costs, CMA-ES usually reduces turnover and improves
net return over fixed thresholds, including in the null case; the null net
return remains negative, so this is avoided friction rather than recovered
alpha.

The large positive returns at `S = 1` and `S = 2` reflect deliberately strong,
stationary synthetic drifts. They are not calibrated to historical FX and do
not estimate live performance. This sweep tests signal recovery and cost
response only. The full seed-cluster output is in
`signal_cost_sensitivity_result.json`.
