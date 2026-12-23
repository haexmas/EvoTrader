# Signal-Recovery-Benchmark

## Setup

The experiment uses four controlled H1-like processes: trend continuation,
mean reversion, momentum only in high-volatility blocks, and a null process
with independent returns. Each scenario has two Ridge training seeds and five
independent test seeds per trained model. Ridge uses four fixed features;
CMA-ES evolves only three entry and exit thresholds. The comparison policy uses
the same frozen Ridge core with fixed thresholds. Both pay the same synthetic
half-spread and per-order commission.

Run with:

```bash
PYTHONPATH=src python -m experiments.signal_recovery_benchmark \
  --out experiments/signal_recovery_result.json
```

## Results

| Scenario | Mean score/return correlation | Mean sign accuracy | Evolved cumulative log-return approximation (%) | Fixed-threshold cumulative log-return approximation (%) | Evolved positive tests |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trend | +0.298 | 62.3% | +30.70% | +30.31% | 10/10 |
| Mean reversion | +0.410 | 67.9% | +34.62% | +32.09% | 10/10 |
| Volatility-gated | +0.129 overall; +0.172 active / −0.006 inactive | 53.2% | +12.88% | +12.00% | 10/10 |
| Null | +0.009 | 49.7% | −4.86% | −4.88% | 0/10 |

Return values are cumulative log-return approximations: the objective sums
signed log returns and subtracts relative costs; they are not compounded simple
percentage returns. The benchmark output records this unit as
`return_unit`.

For the volatility-gated scenario, the mean evolved entry threshold was `0.201`
in the active regime and `0.458` in the quiet regime, in the intended order.

Each scored segment starts flat after feature warm-up and charges a terminal
close cost when the final position is open.

## Reading the result

The Ridge direction core recovers the deliberately strong trend and
mean-reversion signals on independent generated paths. Its correlation in the
null scenario stays close to zero, and both policies lose on average after the
synthetic costs. The regime-specific thresholds move in the expected direction
for the volatility-gated process. CMA-ES improves the mean net result only
slightly over fixed thresholds in the signal scenarios, so most recovery comes
from the Ridge direction core rather than threshold evolution.

These processes deliberately contain strong, stationary signals. The return
levels are not calibrated to historical FX, and the benchmark says nothing
about real-market profitability, execution, or the locked holdout.
