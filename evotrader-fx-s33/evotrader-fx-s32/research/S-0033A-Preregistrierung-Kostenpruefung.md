---
id: S-0033
title: Frozen T-000251 broker cost, Tom-Next rollover, and LOCO fragility audit
status: active
tags:
- fx
- evo-trader
- cost-realism
- tom-next-rollover
- frozen-audit
created: 2026-12-22
holdout_cutoff: 2025-06-30
holdout_contaminated: false
---
## Scope and Zero-Selection Guarantee

This preregistered Stage-1 audit evaluates the **already frozen** `T-000251` (`EVO_CMA_HYSTERESIS`) committee genomes (`cma_committee_genomes.npz`, 12 folds x 5 seeds) across five fixed broker execution and overnight financing regimes (`C0_S32_RECONCILE`, `C1_INST_PRIME_ECN`, `C2_RETAIL_ECN_RAW`, `C3_RETAIL_CFD_ALL_IN`, `C4_11NY_DELAY_AND_OPTION_CUT_STRESS`), computes its analytical/numerical break-even cost and swap-spread frontier, and measures frozen Leave-One-Currency-Out (LOCO) and macro-regime fragility.

- **The T-000251 CMA committee is not refitted or selected.** The Ridge comparator is refit per fold using the existing S-0032 procedure and is reported as a reference.
- **Holdout (`>= 2025-07-01`) remains unloaded and unopened.**
- **Rollover convention:** T+2/T+1 value dates use a weekday-only proxy. Currency-specific and bank holidays are not modeled, so the resulting rollover is approximate.
- **Multiplicity:** Stage 1 adds `0` selectable model arms (`K_project` remains `208`). Any subsequent exploratory feature/exposure ablations (`S-0033B`) run strictly after `S-0033A` and increment `K_project` for all `12` new diagnostic variants (`208 -> 220`), without eligibility for holdout promotion.
