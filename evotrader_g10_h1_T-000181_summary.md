# T-000181 Gate Summary (boundary-corrected rerun)

Data cutoff: 2025-06-30 23:00 UTC; no post-cutoff bars in the store.
Signal universe: 28 G10 combinations; traded universe: 10 pairs at 0.10x each (1.0x total).
Walk-forward: 29 folds; train 6,000; purge 96; inner validation 1,000; OOS 500 bars.
G2 uses a conservative K_eff=253,130 because earlier candidate-weekly series were not archived in aligned form; the Sidak bootstrap tail is below 1/100,000 and therefore not estimable with this run count.

| Model | Gate | Result |
|---|---|---|
| LIN_RIDGE | G1 | FAIL |
| LIN_RIDGE | G2 | FAIL |
| LIN_RIDGE | G3 | FAIL |
| LIN_RIDGE | G4 | FAIL |
| LIN_RIDGE | G5 | PASS |
| LIN_RIDGE | G6 | FAIL |

## LIN_RIDGE

Trades: 6603; gross EV -1.753 bps; mean cost 2.979 bps; net EV -4.733 bps / -0.217 R; cluster t -12.138; DSR-inspired approximation 2.78e-66.
Positive folds: 1/29 (3.4%); median fold -0.898%; total return -26.73%; chained maxDD 26.82%.
Costs 0.00x: EV -1.753 bps, return -10.80%; 1.00x: EV -4.733 bps, return -26.73%; 1.25x: EV -5.478 bps, return -30.25%, maxDD 30.32%; 1.50x: EV -6.222 bps, return -33.59%, maxDD 33.66%.

| EVO_CMA_LINEAR | G1 | FAIL |
| EVO_CMA_LINEAR | G2 | FAIL |
| EVO_CMA_LINEAR | G3 | FAIL |
| EVO_CMA_LINEAR | G4 | FAIL |
| EVO_CMA_LINEAR | G5 | FAIL |
| EVO_CMA_LINEAR | G6 | FAIL |

## EVO_CMA_LINEAR

Trades: 0; gross EV 0.000 bps; mean cost 0.000 bps; net EV 0.000 bps / 0.000 R; cluster t 0.000; DSR-inspired approximation 2.23e-06.
Positive folds: 0/29 (0.0%); median fold 0.000%; total return 0.00%; chained maxDD 0.00%.
Costs 0.00x: EV 0.000 bps, return 0.00%; 1.00x: EV 0.000 bps, return 0.00%; 1.25x: EV 0.000 bps, return 0.00%, maxDD 0.00%; 1.50x: EV 0.000 bps, return 0.00%, maxDD 0.00%.
