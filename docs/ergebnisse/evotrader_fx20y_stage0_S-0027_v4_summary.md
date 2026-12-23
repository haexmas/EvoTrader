# Stufe-0-Sandbox Diagnose-Report (`2007-01` bis `2013-12`)

- **Spread-Quelle:** `causal_hourly_rolling_250d_p75`
- **SL/TP/Trailing-Geometrie:** logarithmisch spiegel-symmetrisch.
- **Exitprofil:** E0_H4_TRAIL; E1 war in diesem Lauf nicht geöffnet.
- **Schocktests:** bestanden; EURUSD- und EURCHF-Schock haben keine Vergangenheitswerte geändert.
- **Zeitgrenze:** 2014+ und Holdout nicht geladen.
- **Multiple Testing:** K(S-0027) = 30; K mit S-0025 = 43; DSR approximativ.
- **Baseline:** Zufallsrichtung auf denselben OOS-Einstiegszeitpunkten; Excess-Net-EV-Gate +1,5 bps.

## Walk-forward-Ergebnisse

| barrier_profile   | archetype             | model     |   sandbox_folds |   positive_folds |   trades |   gross_ev_bps |   net_ev_bps |   paired_random_gross_ev_bps |   paired_random_net_ev_bps |   excess_net_ev_bps |   t_cluster_sandbox |   total_return_pct |   chained_maxdd_pct | promote_to_T184_candidate   |   dsr_s0027_approx |   dsr_project_approx |   dsr_sensitivity_k171_approx |
|:------------------|:----------------------|:----------|----------------:|-----------------:|---------:|---------------:|-------------:|-----------------------------:|---------------------------:|--------------------:|--------------------:|-------------------:|--------------------:|:----------------------------|-------------------:|---------------------:|------------------------------:|
| E0_H4_TRAIL       | LONDON_EXPANSION      | RIDGE_REF |              11 |                4 |      785 |    0.000717665 |    -1.88022  |                     0.763479 |                  -1.11294  |           -0.767277 |           -1.13248  |          -13.7221  |            17.5603  | False                       |        0.000390885 |          0.000196975 |                   1.46523e-05 |
| E0_H4_TRAIL       | LONDON_EXPANSION      | SEP_CMA   |              11 |                8 |      595 |    3.08465     |     1.21075  |                     3.57727  |                   1.70235  |           -0.491606 |            0.575806 |            7.46976 |             9.58237 | False                       |        0.0930637   |          0.0685287   |                   0.0200775   |
| E0_H4_TRAIL       | POST_LONDON_REVERSION | RIDGE_REF |              11 |                3 |      768 |   -2.96271     |    -4.94425  |                    -1.35261  |                  -3.33002  |           -1.61423  |           -2.8478   |          -31.5946  |            31.9908  | False                       |        3.61307e-05 |          1.73975e-05 |                   1.14506e-06 |
| E0_H4_TRAIL       | POST_LONDON_REVERSION | SEP_CMA   |              11 |                5 |      409 |    1.30169     |    -0.683815 |                    -2.66532  |                  -4.65314  |            3.96932  |           -0.274316 |           -2.75806 |            10.8974  | False                       |        0.0127537   |          0.00790542  |                   0.00122387  |
| E0_H4_TRAIL       | TWO_REGIME_GATE       | RIDGE_REF |              11 |                6 |     1121 |   -0.423606    |    -2.38592  |                    -1.49619  |                  -3.46084  |            1.07491  |           -1.55653  |          -23.468   |            29.7901  | False                       |        8.54663e-06 |          2.98829e-06 |                   5.55302e-08 |
| E0_H4_TRAIL       | TWO_REGIME_GATE       | SEP_CMA   |              11 |                7 |      993 |    3.44438     |     1.52586  |                     1.35064  |                  -0.566122 |            2.09198  |            0.975217 |           16.3599  |             9.54957 | False                       |        0.161799    |          0.120451    |                   0.0351588   |

## Jahresabdeckung

|   year |   h1_bars |   eurusd_real_share |   g10_neighbor_ok_share |   active_pairs_at_80pct |   min_pair_real_share | low_coverage_pairs                 |   tradable_bars |   mean_full_spread_bps |   mean_h4_atr14_bps |
|-------:|----------:|--------------------:|------------------------:|------------------------:|----------------------:|:-----------------------------------|----------------:|-----------------------:|--------------------:|
|   2007 |      6264 |            1        |                       1 |                      24 |              0        | AUDCAD,GBPCAD,GBPJPY,NZDUSD        |            4795 |               1.09524  |             24.0344 |
|   2008 |      6288 |            1        |                       1 |                      24 |              0        | AUDCAD,GBPCAD,GBPJPY,NZDUSD        |            5346 |               1.39244  |             50.4131 |
|   2009 |      6264 |            0.999361 |                       1 |                      24 |              0        | AUDCAD,GBPCAD,GBPJPY,NZDUSD        |            5320 |               1.2504   |             48.5261 |
|   2010 |      6262 |            1        |                       1 |                      23 |              0.250878 | AUDNZD,EURAUD,GBPCAD,GBPNZD,USDJPY |            5321 |               0.905868 |             44.7376 |
|   2011 |      6240 |            1        |                       1 |                      28 |              1        | nan                                |            5304 |               0.841194 |             43.7026 |
|   2012 |      6266 |            1        |                       1 |                      28 |              0.996649 | nan                                |            5326 |               0.774571 |             31.4353 |
|   2013 |      6264 |            1        |                       1 |                      28 |              0.995849 | nan                                |            5324 |               0.580881 |             27.3201 |

## Entscheidung

Kein Archetyp besteht alle Gates (Net EV ≥ +1,0 bps, Cluster-t ≥ 1,8, Excess-Net-EV ≥ +1,5 bps, DSR ≥ 0,90). Daher kein Aufstieg zu T-000184. Der stärkste Kandidat ist TWO_REGIME_GATE / SEP_CMA mit +1,526 bps Netto-EV, +2,092 bps Excess-EV, t = 0,975 und DSR ≈ 0,162.

Die DSR ist nur eine Sensitivitätskennzahl: die historische Verteilung der Sharpe-Werte aller früheren Arme liegt nicht vor; verwendet wurde die Dispersion der aktuellen sechs Modellarme.

V4 Trials im privaten Register: T-000218 bis T-000225.
