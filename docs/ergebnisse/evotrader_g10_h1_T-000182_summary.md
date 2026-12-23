# T-000182 Gate Summary (simulator-corrected rerun)

Data cutoff: 2025-06-30 23:00 UTC; no post-cutoff bars in the store.
Signal universe: 28 G10 combinations; traded universe: 10 pairs at 0.10x each (1.0x total).
Walk-forward: 29 folds; train 6,000; purge 96; inner validation 1,000; OOS 500 bars.
G2 uses K_eff=11 registered Dev-OOS model arms (9 prior arms in S-0025 plus the two predeclared T182 arms). Internal CMA training/validation candidates were excluded because they were not selected on OOS.

| Model | Gate | Result |
|---|---|---|
| LIN_RIDGE | G1 | FAIL |
| LIN_RIDGE | G2 | FAIL |
| LIN_RIDGE | G3 | FAIL |
| LIN_RIDGE | G4 | FAIL |
| LIN_RIDGE | G5 | PASS |
| LIN_RIDGE | G6 | FAIL |

## LIN_RIDGE

Trades: 6986; gross EV -0.593 bps; mean cost 2.986 bps; net EV -3.580 bps / -0.158 R; cluster t -7.682; DSR-inspired approximation 9.112e-30.
Positive folds: 4/29 (13.8%); median fold -0.801%; total return -21.97%; chained maxDD 22.02%.
Costs 0.00x: EV -0.593 bps, return -3.88%; 1.00x: EV -3.580 bps, return -21.97%; 1.25x: EV -4.326 bps, return -25.94%, maxDD 25.98%; 1.50x: EV -5.073 bps, return -29.70%, maxDD 29.74%.

| EVO_CMA_LINEAR | G1 | FAIL |
| EVO_CMA_LINEAR | G2 | FAIL |
| EVO_CMA_LINEAR | G3 | FAIL |
| EVO_CMA_LINEAR | G4 | FAIL |
| EVO_CMA_LINEAR | G5 | FAIL |
| EVO_CMA_LINEAR | G6 | FAIL |

## EVO_CMA_LINEAR

Trades: 1385; gross EV 0.354 bps; mean cost 3.047 bps; net EV -2.693 bps / -0.094 R; cluster t -2.652; DSR-inspired approximation 1.061e-09.
Positive folds: 11/29 (37.9%); median fold -0.043%; total return -3.60%; chained maxDD 4.19%.
Costs 0.00x: EV 0.354 bps, return 0.55%; 1.00x: EV -2.691 bps, return -3.60%; 1.25x: EV -3.452 bps, return -4.62%, maxDD 5.14%; 1.50x: EV -4.213 bps, return -5.62%, maxDD 6.09%.
