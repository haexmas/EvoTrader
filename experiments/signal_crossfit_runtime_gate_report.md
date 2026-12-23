# Chronological Ridge calibration and runtime gate

## Protocol

This is a synthetic-only comparison of in-sample versus chronological OOF Ridge scores and a causal 96-observation runtime gate. Both Ridge arms optimize thresholds on the same 366-bar calibration tail and use the same 1.05 decoder. The in-sample Ridge is fit on all 920 training bars; the OOF Ridge is fit on the first 550 labels, followed by a two-decision-index purge before threshold calibration. The gate observes only completed outcomes through decision t-2; during its 96-observation warm-up it is open. It monitors the net returns of a continuously evaluated shadow policy so it can turn back on after a good window.

There are 30 independent training clusters and 20 test paths per cluster. CMA-ES uses 12 generations × 16 candidates. Costs are C=1 and C=5. Four primary contrasts were fixed in the preregistration. Paired cluster-mean t intervals and t tests target mean net return; Holm correction covers those four tests. Sign tests are secondary and target direction/median, not the same estimand.

## Results

| Condition | C | Fit | Gate | Mean net | Mean turnover | Gate on fraction |
|---|---:|---|---|---:|---:|---:|
| stationary | 1 | in_sample | off | 9.4594% | 227.1 | 100.0% |
| stationary | 1 | in_sample | rolling_shadow_net_96 | 8.0082% | 198.0 | 79.6% |
| stationary | 1 | chronological_oof | off | 7.7887% | 232.7 | 100.0% |
| stationary | 1 | chronological_oof | rolling_shadow_net_96 | 6.7150% | 201.2 | 75.3% |
| stationary | 5 | in_sample | off | 4.6364% | 128.0 | 100.0% |
| stationary | 5 | in_sample | rolling_shadow_net_96 | 2.8129% | 112.8 | 61.2% |
| stationary | 5 | chronological_oof | off | 3.3997% | 115.9 | 100.0% |
| stationary | 5 | chronological_oof | rolling_shadow_net_96 | 2.4284% | 108.2 | 59.5% |
| collapse | 1 | in_sample | off | -2.1116% | 302.8 | 100.0% |
| collapse | 1 | in_sample | rolling_shadow_net_96 | -1.0430% | 144.2 | 42.6% |
| collapse | 1 | chronological_oof | off | -1.9984% | 297.7 | 100.0% |
| collapse | 1 | chronological_oof | rolling_shadow_net_96 | -1.1232% | 150.2 | 41.9% |
| collapse | 5 | in_sample | off | -5.3072% | 159.4 | 100.0% |
| collapse | 5 | in_sample | rolling_shadow_net_96 | -2.0036% | 60.6 | 27.1% |
| collapse | 5 | chronological_oof | off | -4.3872% | 134.4 | 100.0% |
| collapse | 5 | chronological_oof | rolling_shadow_net_96 | -2.0165% | 58.8 | 26.3% |
| null | 1 | in_sample | off | -1.7068% | 281.4 | 100.0% |
| null | 1 | in_sample | rolling_shadow_net_96 | -1.1187% | 166.2 | 44.2% |
| null | 1 | chronological_oof | off | -1.6321% | 257.3 | 100.0% |
| null | 1 | chronological_oof | rolling_shadow_net_96 | -0.8934% | 150.0 | 42.1% |
| null | 5 | in_sample | off | -1.6529% | 50.4 | 100.0% |
| null | 5 | in_sample | rolling_shadow_net_96 | -1.3107% | 39.6 | 26.2% |
| null | 5 | chronological_oof | off | -1.0200% | 32.5 | 100.0% |
| null | 5 | chronological_oof | rolling_shadow_net_96 | -1.1722% | 36.4 | 18.2% |

## Primary paired contrasts

| Contrast | Mean delta | 95% t interval | Median delta | IQR | Paired t p | Holm p | Sign p | Positive clusters |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| null_oof_minus_in_sample_C1_gate_off | 0.0747% | [-0.6928%, 0.8423%] | 0.4520% | [-0.2802%, 1.1254%] | 0.8435 | 0.8435 | 0.09874 | 20/30 |
| stationary_oof_minus_in_sample_C1_gate_off | -1.6706% | [-3.2369%, -0.1044%] | -0.7990% | [-2.0700%, 0.0839%] | 0.03739 | 0.1116 | 0.04277 | 9/30 |
| null_gate_on_minus_off_C1_oof | 0.7387% | [0.0469%, 1.4305%] | 0.2884% | [-0.2091%, 1.0201%] | 0.0372 | 0.1116 | 0.136 | 19/30 |
| collapse_gate_on_minus_off_C1_oof | 0.8752% | [0.4773%, 1.2731%] | 0.6614% | [0.0959%, 1.6629%] | 0.0001021 | 0.0004083 | 0.001431 | 24/30 |

## Readout

- For null at C=1 with the gate off, chronological OOF changes net return by 0.07% versus the in-sample fit (Holm p=0.8435); mean turnover changes from 281.4 to 257.3. The paired turnover delta is -24.0 with a descriptive 95% t interval of [-136.3, 88.3], which includes zero.
- For stationary at C=1 with the gate off, chronological OOF changes net return by -1.67% versus the in-sample fit; this primary contrast does not pass the four-test Holm correction (Holm p=0.1116).
- For collapse at C=1 with OOF calibration, enabling the runtime gate changes mean net return from -2.00% to -1.12% and turnover from 297.7 to 150.2; the paired mean delta is 0.88%. This primary contrast passes the four-test Holm correction (Holm p=0.0004083). The gated mean net return is negative.
- For null at C=1, the gate changes mean net return from -1.63% to -0.89% and turnover from 257.3 to 150.0; this primary contrast does not pass the four-test Holm correction (Holm p=0.1116).
- Signal retention: for stationary at C=1 with OOF calibration, the gate changes mean net return from 7.79% to 6.71%. The paired mean delta is -1.07% with an unadjusted 95% t interval of [-1.88%, -0.27%], which excludes zero. This comparison is secondary, but it measures what the gate costs when the signal persists and must be weighed against the collapse result.
- At C=5 in collapse, the OOF gate changes mean net return from -4.39% to -2.02%, with turnover 134.4 to 58.8. This cost-stress result is descriptive.

## Scope limits

The in-sample arm deliberately overlaps Ridge fitting and threshold selection. The OOF arm uses a smaller Ridge fit, so any difference includes the cost of less Ridge training data. The runtime gate uses a shadow policy and constant synthetic spread-plus-commission costs. This experiment does not call production `fx_costs.py` or `backtest.py`, model session-dependent spreads/slippage, or estimate historical FX performance.
