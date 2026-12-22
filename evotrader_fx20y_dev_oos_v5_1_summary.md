# EvoTrader v5.1 Dev-OOS

## Entscheidung

**HARD_STOP_EURUSD_PRICE_G10_SEARCH_DO_NOT_OPEN_HOLDOUT**. Die Preis-/G10-Stärke-Suche wird beendet. Der Holdout ab `2025-07-01` wurde nicht geladen.

## Daten und Lauf

- 28 Dukascopy-G10-Paare für `2014-01-01` bis `2025-06-30` über FWBG geladen.
- FWBG exportierte nach einer kleinen optionalen Erweiterung `S = Ask-Close − Bid-Close` stündlich, ohne das bisherige Standard-CSV-Schema zu verändern.
- Merge-Audit: bestanden; ab 2011 alle 28 Paare mindestens 80 % abgedeckt, EURUSD-`S` zu 100 % befüllt. Maximaler Kerzenschluss ist exakt `2025-07-01 00:00 UTC`.
- Der Dev-OOS-Lauf wertete 28 vollständige Folds aus, aber nur bis zum Bar-Open `2025-03-25 09:00 UTC` (Schluss `10:00 UTC`). Die verfügbaren Daten bis Ende Juni lagen außerhalb des letzten vollständigen 2.500-Bar-Folds. Es wurde kein zweiter Lauf nach Sichtung gestartet.
- Eingefroren: `E0_H4_TRAIL`; CMA-Budget `40 × 22 × 5`; Coinflip-Benchmark an denselben Einstiegszeitpunkten.

## Selektierbare Arme

| Arm | Trades | Netto-EV | Excess-EV | Cluster-t (Netto / Excess) | positive Folds | DSR | 1,25× Kosten-EV |
|---|---:|---:|---:|---:|---:|---:|---:|
| `TWO_REGIME_GATE / SEP_CMA` (K=45) | 2.998 | −1,20 bps | +0,59 bps | −1,68 / +0,88 | 12/28 (42,9 %) | 0,000049 | −1,57 bps |
| `OVERLAP_ASIA_SPLIT / SEP_CMA` (K=77) | 2.062 | −0,78 bps | +0,99 bps | −0,85 / +1,15 | 12/28 (42,9 %) | 0,000519 | −1,15 bps |

Beide Kandidaten verfehlen die Mindestwerte (`Netto-EV ≥ +1,5 bps`, `Excess-EV ≥ +1,5 bps`, `t_excess ≥ 2`, DSR `≥ 0,95`, positive Folds `≥ 60 %`, 1,25× Kosten-EV `≥ 0`). Die Gesamtreturns waren `−30,1 %` beziehungsweise `−14,9 %`; MaxDD `35,6 %` beziehungsweise `26,5 %`.

## Register und Prüfungen

- Eingetragen als `T-000226` bis `T-000229` auf S-0025 (zwei selektierbare Arme plus zwei Ridge-Diagnosen). Der Eintrag dokumentiert das tatsächliche Fold-Ende am 25.03.2025.
- Das v5.1-Paket: 7/7 Tests bestanden; Compile-Check bestanden.
- Adaptertest: 10/10 bestanden. FWBG-Hauptsuite: 2.905 bestanden, 37 übersprungen; ein separater IG-Broker-Test konnte `fwbg_broker_ig` in der Umgebung nicht importieren.

## Dateien

- [Ergebnis-ZIP](</home/haex/Projekte/EvoTrader/evotrader_fx20y_dev_oos_v5_1_results.zip>) – Entscheidungsdatei, Tabellen, Trades, Wochen, Gewichte und Merge-Audit.
- [Bericht](</home/haex/fwbg/test_results/eurusd_dev_oos_2014_2025h1_v5_1/dev_oos_report.md>)
- [Originales v5.1-Paket](</home/haex/Projekte/EvoTrader/evotrader_eurusd_dev_oos_v5_1.zip>)
- Daten liegen unter `fwbg/data/evotrader/dukascopy_fx20y_2014_2025h1` und `fwbg/data/evotrader/dukascopy_fx20y_preholdout`.
