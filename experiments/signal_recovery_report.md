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

| Scenario | Mean score/return correlation | Mean sign accuracy | Evolved mean net return | Fixed-threshold mean net return | Evolved positive tests |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trend | +0.290 | 61.2% | +30.17% | +29.64% | 10/10 |
| Mean reversion | +0.414 | 68.0% | +34.11% | +31.98% | 10/10 |
| Volatility-gated | +0.132 overall; +0.172 active / +0.003 inactive | 53.6% | +13.58% | +13.26% | 10/10 |
| Null | +0.017 | 50.4% | −1.62% | −1.86% | 2/10 |

For the volatility-gated scenario, the mean evolved entry threshold was `0.210`
in the active regime and `0.599` in the quiet regime, in the intended order.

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
