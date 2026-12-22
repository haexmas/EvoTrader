# S-0033A: Vorregistrierte Kosten-, Swap- und Fragilitaetspruefung des eingefrorenen `T-000251`

- **Eingefrorene Quelle:** `T-000251` (`cma_committee_genomes.npz`); die 60 CMA-Genome bleiben unverändert. Der Ridge-Referenzarm wird je Fold nach dem bestehenden S-0032-Verfahren angepasst.
- **Holdout ab `2025-07-01`:** `Nicht geladen`.
- **Kostenannahmen:** `C1` bis `C4` sind generische modellierte Stressfälle, keine Kalibrierung auf einen festgelegten Broker.
- **Rollover:** T+2/T+1 nutzt eine Wochentags-Näherung ohne Währungsfeiertage.
- **Break-Even-Grenze unter den C1-Annahmen:** Das Modell bleibt rechnerisch positiv bis zu einem gesamten modellierten Paar-Swap-Spread von **`268 bps/Jahr`** (`134 bps/Jahr` je Leg) bzw. bis zum **`4.47×`-Fachen** der C1-Ausführungskosten.

## 1. Broker-Kosten- & Übernacht-Finanzierungsszenarien (`2014–2025H1`)

| scenario                            | model                    |   mean_gross_exposure |   daily_l1_turnover |   spot_bps_wk |   net_swap_carry_bps_wk |   exec_cost_bps_wk |   net_bps_week |   ci95_low_bps_wk |   ci95_high_bps_wk |   weekly_sharpe |   p_one_sided | profitable_folds   |   total_return_pct |   maxdd_pct |
|:------------------------------------|:-------------------------|----------------------:|--------------------:|--------------:|------------------------:|-------------------:|---------------:|------------------:|-------------------:|----------------:|--------------:|:-------------------|-------------------:|------------:|
| C0_S32_RECONCILE                    | T000251_EVO_CMA_FROZEN   |              0.748843 |           0.0673264 |       2.34129 |               0.252438  |           0.250486 |       2.33722  |         -0.538342 |            5.12728 |       0.472762  |     0.0544124 | 9/12               |           14.616   |     6.17074 |
| C0_S32_RECONCILE                    | T000250_RIDGE_REF_FROZEN |              1        |           0.0967796 |       2.16397 |               0.581647  |           0.353915 |       2.37147  |         -1.5871   |            6.35018 |       0.338     |     0.125687  | 9/12               |           14.4102  |     9.16093 |
| C1_INST_PRIME_ECN                   | T000251_EVO_CMA_FROZEN   |              0.748843 |           0.0673264 |       2.34129 |              -0.133027  |           0.493182 |       1.70899  |         -1.16216  |            4.49656 |       0.345726  |     0.120356  | 9/12               |           10.377   |     6.53477 |
| C1_INST_PRIME_ECN                   | T000250_RIDGE_REF_FROZEN |              1        |           0.0967796 |       2.16397 |               0.0886442 |           0.685798 |       1.54666  |         -2.41725  |            5.51781 |       0.220258  |     0.227323  | 6/12               |            8.88547 |    10.1504  |
| C2_RETAIL_ECN_RAW                   | T000251_EVO_CMA_FROZEN   |              0.748843 |           0.0673264 |       2.34129 |              -0.673008  |           0.756272 |       0.905811 |         -1.95703  |            3.69571 |       0.183298  |     0.266881  | 8/12               |            5.1848  |     6.94256 |
| C2_RETAIL_ECN_RAW                   | T000250_RIDGE_REF_FROZEN |              1        |           0.0967796 |       2.16397 |              -0.632641  |           1.05326  |       0.45796  |         -3.51563  |            4.41741 |       0.0651781 |     0.412429  | 5/12               |            1.99975 |    11.6085  |
| C3_RETAIL_CFD_ALL_IN                | T000251_EVO_CMA_FROZEN   |              0.748843 |           0.0673264 |       2.34129 |              -1.12242   |           0.910581 |       0.302049 |         -2.55373  |            3.0898  |       0.0611324 |     0.417784  | 7/12               |            1.4429  |     7.24435 |
| C3_RETAIL_CFD_ALL_IN                | T000250_RIDGE_REF_FROZEN |              1        |           0.0967796 |       2.16397 |              -1.2329    |           1.2662   |      -0.355162 |         -4.33257  |            3.60066 |      -0.0505286 |     0.56811   | 5/12               |           -2.85776 |    13.4692  |
| C4_11NY_DELAY_AND_OPTION_CUT_STRESS | T000251_EVO_CMA_FROZEN   |              0.748843 |           0.0673264 |       2.35032 |              -0.673008  |           0.858205 |       0.812748 |         -2.06522  |            3.63347 |       0.162527  |     0.290551  | 9/12               |            4.58958 |     7.18186 |
| C4_11NY_DELAY_AND_OPTION_CUT_STRESS | T000250_RIDGE_REF_FROZEN |              1        |           0.0967796 |       2.54991 |              -0.632641  |           1.20552  |       0.690733 |         -3.20408  |            4.66247 |       0.0994075 |     0.367865  | 5/12               |            3.45145 |    11.1797  |

## 2. Eingefrorene Leave-One-Currency-Out-Fragilität (`T-000251`)

| excluded_currency   |   c0_net_bps_week |   c0_weekly_sharpe |   c1_inst_net_bps_week |   c1_inst_weekly_sharpe | c1_profitable_folds   |   c1_maxdd_pct |
|:--------------------|------------------:|-------------------:|-----------------------:|------------------------:|:----------------------|---------------:|
| EUR                 |           1.95697 |           0.396124 |               1.36292  |                0.27589  | 9/12                  |        6.49873 |
| GBP                 |           1.76838 |           0.354747 |               1.17929  |                0.236528 | 9/12                  |        5.07494 |
| AUD                 |           1.79094 |           0.382573 |               1.21887  |                0.260405 | 9/12                  |        6.00914 |
| NZD                 |           2.03161 |           0.429206 |               1.45956  |                0.308374 | 8/12                  |        7.76912 |
| CAD                 |           2.79831 |           0.575915 |               2.20115  |                0.453    | 8/12                  |        4.98026 |
| CHF                 |           2.05387 |           0.430285 |               1.50572  |                0.315478 | 8/12                  |        5.75484 |
| JPY                 |           1.13315 |           0.283702 |               0.598172 |                0.149799 | 7/12                  |        6.66309 |

## 3. Makro-Regime-Zerlegung (`T-000251`)

| regime                             | folds          |   weeks |   mean_exposure |   c0_net_bps_wk |   c0_sharpe |   c1_inst_net_bps_wk |   c1_inst_sharpe |   c1_spot_bps_wk |   c1_swap_bps_wk |   c1_exec_cost_bps_wk |
|:-----------------------------------|:---------------|--------:|----------------:|----------------:|------------:|---------------------:|-----------------:|-----------------:|-----------------:|----------------------:|
| R1_QE_LOW_RATE_2014_2016           | 2014,2015,2016 |     157 |        0.605135 |        0.946564 |    0.182183 |             0.361819 |        0.0696167 |         0.770833 |        0.173372  |              0.576296 |
| R2_LATE_CYCLE_LOW_VOL_2017_2019    | 2017,2018,2019 |     157 |        0.685972 |        3.60777  |    0.778656 |             3.14081  |        0.677676  |         3.34748  |        0.0569517 |              0.272179 |
| R3_PANDEMIC_ZIRP_2020_2021         | 2020,2021      |     105 |        0.928462 |        3.74349  |    0.748792 |             3.20691  |        0.641248  |         4.01716  |       -0.455877  |              0.343707 |
| R4_INFLATION_HIKE_SHOCK_2022_2023  | 2022,2023      |     104 |        0.693256 |        0.291015 |    0.073378 |            -0.464006 |       -0.116991  |         0.56783  |       -0.335687  |              0.67812  |
| R5_CARRY_UNWIND_TARIFF_2024_2025H1 | 2024,2025H1    |      78 |        0.998187 |        3.38365  |    0.559368 |             2.39706  |        0.396991  |         3.55567  |       -0.425623  |              0.719036 |
