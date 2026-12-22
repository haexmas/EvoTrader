---
id: S-0032
title: FX daily 10:00-NY dollar-neutral hysteresis with BIS daily policy rates and CFTC TFF
status: active
tags:
- fx
- evo-trader
- daily-10ny
- bis-cbpol
- cftc-tff
- hysteresis
- dollar-neutral
created: 2026-12-22
holdout_cutoff: 2025-06-30
holdout_contaminated: false
success_criteria:
  min_sharpe: 0.5
  min_trades: 100.0
  max_drawdown: 0.25
  min_fold_stability: 0.5
  max_p_value: 0.1
---
## Hypothesis

Across seven G10 non-USD/USD currency pairs (`EUR, GBP, AUD, NZD, CAD, CHF, JPY`), replacing 56-day-lagged monthly interbank proxies and aggregated legacy COT with official daily central bank policy rates (`BIS WS_CBPOL`, observation date plus an eight-calendar-day availability buffer) and disaggregated `CFTC Traders in Financial Futures (TFF)` positioning—combined with a stateful `sep-CMA-ES` agent featuring a `Flat` deadzone, holding hysteresis, and nonlinear crowding/risk-off gates—achieves net weekly Sharpe >= 0.50, positive performance under `1.25x` execution costs plus a `50 bps/year` carry financing haircut, and project-wide Deflated Sharpe significance through `2025-06-30`.

## Predeclared Arms

1. `RIDGE_TFF_BIS_REF`: Pooled no-intercept Ridge control (`alpha = 250.0`) on the identical six currency features, weekly Tuesday `10:00 America/New_York` top-two/bottom-two rebalance, turnover-only costs.
2. `EVO_CMA_HYSTERESIS`: Five-seed `sep-CMA-ES` portfolio-weight committee (`14` continuous parameters per seed) evaluated daily at `10:00 America/New_York` using features strictly completed prior to `10:00 NY`, pairwise `Flat` deadzone (`0%`, `50%`, or `100%` gross exposure, net USD identically `0`), and sticky-holding hysteresis.

## Fixed multiplicity and cost interpretation

- The FWBG register snapshot before evaluation has 206 distinct configurations with recorded metrics. Add these two declared arms without a correlation discount: `K_project = 208`.
- The stressed annual funding haircut is `0.005` per unit of gross exposure. At 100% gross exposure, this is 50 bps/year. The base run uses the carry proxy without this extra haircut.
- The BIS availability date is observation date plus eight calendar days, a conservative date-level buffer for the BIS mid-week release cadence; it is not a historical BIS release-vintage reconstruction. TFF data are delayed seven calendar days.
- The holdout begins 2025-07-01 and remains unopened. The proposed period through 2026-12-31 is incomplete as of the preregistration date 2026-12-22; a single final holdout evaluation can occur only after its data window has ended and the frozen data have been assembled.

## Run registration

The two arms are registered through the private FWBG research register as part of the command-line run. No CLI option disables registration.
