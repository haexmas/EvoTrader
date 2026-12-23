# T-000183 Gate Summary (causal execution and label correction)

Data cutoff: 2025-06-30 23:00 UTC; no post-cutoff bars in the store.
Signal universe: 28 G10 combinations; traded universe: 10 pairs at 0.10x each (1.0x total).
Walk-forward: 29 folds; train 6,000; purge 96; inner validation 1,000; OOS 500 bars.
G2 uses the ledger-derived K_eff recorded before this run; registered Dev-OOS model arms are counted, internal CMA training/validation candidates are excluded. G6 checks 1.25x return and positive-fold share, 1.50x loss tolerance, and 1.00x drawdown and Return/MaxDD.

| Model | Gate | Result |
|---|---|---|
| LIN_RIDGE | G1 | FAIL |
| LIN_RIDGE | G2 | FAIL |
| LIN_RIDGE | G3 | FAIL |
| LIN_RIDGE | G4 | FAIL |
| LIN_RIDGE | G5 | PASS |
| LIN_RIDGE | G6 | FAIL |

## LIN_RIDGE

Trades: 7151; gross EV -0.399 bps; mean cost 2.980 bps; net EV -3.380 bps / -0.150 R; cluster t -7.145; DSR-inspired approximation 1.492e-25.
Positive folds: 4/29 (13.8%); median fold -0.893%; total return -21.32%; chained maxDD 21.35%.
Costs 0.00x: EV -0.399 bps, return -2.63%; 1.00x: EV -3.380 bps, return -21.32%; 1.25x: EV -4.125 bps, return -25.40%, maxDD 25.43%; 1.50x: EV -4.870 bps, return -29.27%, maxDD 29.29%.

| EVO_CMA_LINEAR | G1 | FAIL |
| EVO_CMA_LINEAR | G2 | FAIL |
| EVO_CMA_LINEAR | G3 | FAIL |
| EVO_CMA_LINEAR | G4 | FAIL |
| EVO_CMA_LINEAR | G5 | FAIL |
| EVO_CMA_LINEAR | G6 | FAIL |

## EVO_CMA_LINEAR

Trades: 1250; gross EV 0.165 bps; mean cost 3.074 bps; net EV -2.909 bps / -0.139 R; cluster t -2.633; DSR-inspired approximation 8.692e-11.
Positive folds: 8/29 (27.6%); median fold -0.059%; total return -3.52%; chained maxDD 4.15%.
Costs 0.00x: EV 0.165 bps, return 0.26%; 1.00x: EV -2.904 bps, return -3.52%; 1.25x: EV -3.671 bps, return -4.44%, maxDD 5.00%; 1.50x: EV -4.439 bps, return -5.35%, maxDD 5.84%.
