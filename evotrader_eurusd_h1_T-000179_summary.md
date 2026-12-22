# T-000179 — EvoTrader / EURUSD H1

## Setup

- Quelle: Dukascopy EURUSD H1; Trainingshistorie ab 2022-01-03, OOS-Folds 2023-02-14 bis 2025-06-12.
- Ausschluss: alle Kerzen ab 2025-07-01; Holdout bleibt unberührt.
- 29 chronologische Folds à 500 Bars, je 6.000 Trainingsbars und 750 Validierungsbars.
- MLP: 5 Hidden Units; CMA-ES diagonal, Pop 64, 25 Generationen, 5 Seeds; `lambda_w=0.04`.
- Kosten: gemessener Dukascopy P90 Spread (ca. 1 Pip je Seite), Kommission 0,00003 je Order, Slippage und Swaps.

## Ergebnis gegen die Gates

| Metrik | Ergebnis | Gate | Status |
|---|---:|---:|---|
| Positive OOS-Folds | 7/29 (24.1%) | ≥60% | FAIL |
| Median / schlechtester Fold | -0.364% / -2.734% | >+0,15% / ≥−1,5% | FAIL |
| OOS-Gesamtrendite | -17.16% | positiv | FAIL |
| Fold-Return-Korrelation zu Buy & Hold | r=-0.375 | Im übermittelten Katalog beschädigt/unklar | — |
| Trades gesamt | 229 | ≥250 | FAIL |
| Folds mit 15–40 Trades | 2/29 (6.9%) | ≥80% | FAIL |
| Ø Nettoertrag je Trade | -8.22 bps | ≥+1,5 bis +2,5 bps | FAIL |
| Intra-Fold MaxDD Median / Maximum | 0.80% / 5.07% | ≤1,2% / ≤2,5% | FAIL |
| Verketteter MaxDD | 18.78% | ≤3,5% | FAIL |
| Return / MaxDD | -0.91 | ≥1,0 | FAIL |
| Train→Val Spearman, Gen ≥5 (Mittel / Minimum) | +0.341 / -0.497 | Mittel ≥+0,30, kein später Einbruch | Mittel PASS; Stabilität fraglich |

## Kosten-Stresstest ohne Neutraining

| Kostenfaktor | Gesamtrendite | Positive Folds |
|---:|---:|---:|
| 1,00× | -17.16% | 7/29 |
| 1,25× | -18.68% | 4/29 |
| 1,50× | -20.17% | 3/29 |

## Einordnung

Die zusätzliche Dukascopy-Historie hat längere Trainingsfenster ermöglicht. Dieses konkrete Setup besteht die Abnahme aber nicht: Nur 7 von 29 Folds sind positiv, die Gesamtrendite ist −17,16%, und sowohl der verkettete Drawdown als auch die Handelsfrequenz verfehlen die Gates. Die mittlere Train→Val-Spearman-Korrelation ab Gen 5 liegt über dem Ziel, erklärt aber keine belastbare OOS-Performance.

Die 29-Fold-Stichprobe ist länger als der zuvor verwendete 11-Fold-Lauf; Renditen sind daher nicht direkt vergleichbar. Die Buy-&-Hold-Korrelation-Zielzelle der übermittelten Tabelle war beschädigt, deshalb ist hier nur der Ist-Wert ausgewiesen.

## Dateien im ZIP

`folds.csv`, `all_candidates.csv`, `candidate_weights.npz`, `train_validation_spearman.csv` und `summary.json`.

Research-Register: T-000179 in S-0025.
