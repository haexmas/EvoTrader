# S-0027: EUR/USD 2007–2013 Stage-0, Version 3

## Ergebnis

Der Preflight testet jetzt eine +20%-Trend-Situation, zukünftige Feature-Präfix-Invarianz, Netto-/Brutto-Gleichheit bei Nullkosten und Log-Spiegelung. Die Stops, Ziele und Trailing-Abstände sind dafür logarithmisch spiegel-symmetrisch. **Pytest und unittest: 4 Tests bestanden.** Auf den realen 2007–2013-Daten lagen die Spiegelungsfehler bei `1,47e-11 bps` (E0) und `1,20e-11 bps` (E1), jeweils unter `1e-9 bps`.

Die vollständige Sandbox lief über 11 Testfolds mit 12 Modell-/Exitvarianten. Keine erreicht die Aufstiegsschwelle `Net_EV >= +1,0 bps`, `t_cluster >= 1,8` und mindestens 8 Trades je Fold. Daher gibt es **keine Empfehlung für T-000184**.

Die beste Variante ist `E0_H4_TRAIL / TWO_REGIME_GATE / SEP_CMA`: 7/11 positive Folds, **+1,53 bps Netto-EV**, 993 Trades und `t_cluster=0,98`. Positiver Netto-Ertrag allein reicht hier nicht; die Fold-Unsicherheit bleibt zu hoch.

## Daten

28 G10-H1-Paare wurden über den FWBG-Dukascopy-Adapter von 2006-01-01 bis 2013-12-31 23:00 UTC abgerufen, als Mid-OHLC plus stündlicher `S = Ask-Close − Bid-Close`. Die Auswertung nutzt 2007–2013; Daten ab 2014 wurden beim Laden ausgeschlossen. Der Spread-Zweig war `causal_hourly_rolling_250d_p75`. Die Verfügbarkeitsschranke für EUR/USD-Nachbarn bestand in allen sieben Jahren; das bedeutet nicht, dass alle 28 Einzelpaare schon ab 2007 vollständig vorlagen.

## Ledger und Gültigkeit

Version 3 verwendet log-symmetrische Barrieren. Die früheren Stage-0-Ergebnisse mit additiven Preisbarrieren sind daher nicht mit diesen Zahlen zu vermischen. Die v2-Ergebnisse bleiben separat archiviert. Version 3 ist ebenfalls **nicht K_eff-neutral**: Die Feature-/Session-Diagnose und die 12 Modell-/Exitvarianten tragen zur Auswahl bei. Die aktuellen Varianten stehen in S-0027 als T-000203–T-000217; der frühere fehlerhafte Nulltest bleibt als T-000186/187 erhalten.

Die separaten, in der angehängten Notiz skizzierten DSR- und pfadgleichen Excess-Net-Benchmark-Erweiterungen sind in dieser v3-Änderung nicht enthalten.

## Dateien

- `evotrader_eurusd_20y_stage0_v3.zip`: Quellcode, README und vier Tests.
- `evotrader_fx20y_stage0_S-0027_preflight-v3_results.zip`: vollständige Reports, CSVs und Prüfergebnisse.

Die 142-MB-Marktdaten liegen privat unter `$FWBG_WORKSPACE/data/evotrader/dukascopy_fx20y_stage0`; sie sind nicht im ZIP.
