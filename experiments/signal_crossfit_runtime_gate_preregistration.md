# Preregistration: chronological Ridge calibration and runtime performance gate

## Question

Does separating Ridge fitting from CMA-ES threshold selection reduce null-process turnover, and can a causal runtime performance gate reduce trading after a trained signal collapses without materially harming a stationary signal?

This is a synthetic-only follow-up. It does not open historical FX data or the locked holdout.

## Data-generating conditions

Use the existing stationary trend generator with independent training clusters and held-out test paths:

| Condition | Train signal | Test signal | Purpose |
|---|---:|---:|---|
| `stationary` | 0.5 | 0.5 | Signal-retention control |
| `null` | 0.0 | 0.0 | Detect in-sample score/threshold optimism |
| `collapse` | 0.5 | 0.0 | Test a signal loss after training |

The trend generator at signal strength zero is the same process as its explicit null branch. Costs are synthetic half-spread plus commission, scaled by `C = 1` and `C = 5`.

## Training arms

Both score-calibration arms use the same threshold-calibration decision indices, `682:1048` (366 bars), and the same threshold decoder cap `1.05`.

- **In-sample Ridge:** fit Ridge through `train_end=1050` (indices `128:1048`), then optimize thresholds on `682:1048`. This is the control with overlap between core fitting and threshold selection.
- **Chronological OOF Ridge:** fit Ridge through `train_end=680` (indices `128:678`), purge decision indices `680:682`, then optimize thresholds on `682:1048`. The calibration segment is out of sample for the frozen Ridge core.

The in-sample arm deliberately retains its overlap as a diagnostic control. No refit on the full training window is performed for the OOF arm.

## Runtime gate

Compare the same threshold policy with the gate disabled and enabled. The enabled arm monitors the trailing 96 completed per-bar net returns of a continuously evaluated shadow version of that threshold policy, including synthetic transaction costs. If the trailing sum is non-positive, the executed policy is forced flat; if it becomes positive, the policy may trade again. During the initial 96-observation warm-up, the gate is open. At decision index `t`, the monitor may use completed shadow outcomes only through `t-2`; the two most recent decision outcomes are not yet observable.

The gate rule and its 96-bar window are fixed before the run. CMA-ES optimizes thresholds against the selected gate state, using the same gate logic in training and evaluation.

## Frozen run settings

- 30 independent training clusters per train condition
- 20 independent test paths per cluster; paths are reused across paired arms and signal strengths
- 12 CMA-ES generations, population 16, diagonal mode
- `n_bars=1600`, `train_end_exclusive=1050`
- Costs: `C=1` and `C=5`
- Separate `SeedSequence` domains for training paths, test paths and optimizer streams
- Four primary contrasts, all on mean cluster-level net return:
  1. OOF minus in-sample, `null`, C=1, gate off
  2. OOF minus in-sample, `stationary`, C=1, gate off
  3. Gate on minus off, `null`, C=1, OOF
  4. Gate on minus off, `collapse`, C=1, OOF
- Report paired cluster-mean Student-t 95% intervals and paired one-sample t-test p-values with Holm correction across the four contrasts. Also report sign-test p-values and median/IQR as robustness summaries, not as the same estimand.
- All other cells, including C=5, are secondary/descriptive.

## Interpretation limits

This phase tests threshold calibration and a synthetic runtime gate with the existing low-dimensional evaluator. It does not yet bridge the policy to `fx_costs.py`/`backtest.py`, test dynamic session spreads or slippage, or estimate historical FX performance. A later engine bridge is conditional on the simpler mechanism results and will be specified separately.
