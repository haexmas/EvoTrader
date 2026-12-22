# S-0027: EUR/USD 2007–2013 Stage-0-Sandbox

## Ergebnis

Nach Korrektur des Random-Nulltests lief die vollständige Sandbox über 11 zeitlich geordnete Testfolds, drei Archetypen, Ridge-Referenz und SEP-CMA sowie beide H4-ATR-Exitprofile. **Keine der 12 Modell-/Exitvarianten erreicht die Aufstiegsschwelle** von Netto-EV ≥ +1,0 bps, geclustertem t ≥ 1,8 und mindestens 8 Trades je Fold. Daher gibt es keine Empfehlung für T-000184.

Die beste Variante ist `E1_H4_FIXED / LONDON_EXPANSION / SEP_CMA`: 8/11 positive Folds, **+2,81 bps Netto-EV pro Trade**, 597 Trades und **t=1,28**. Die Rendite ist positiv, aber die Unsicherheit bleibt zu hoch. `E0_H4_TRAIL / LONDON_EXPANSION / SEP_CMA` erreicht +1,86 bps und t=0,95; `E1_H4_FIXED / TWO_REGIME_GATE / SEP_CMA` +2,01 bps und t=1,24.

## Preflight-Korrektur

Der ursprüngliche Preflight brach ab, weil er einen festen Random-Richtungsbaseline nahe null verlangte. Auf dem historischen EUR/USD-Pfad war das nicht verlässlich, da Marktdrift und pfadabhängige Ein-/Ausstiege den Mittelwert verschieben können. Die alte Prüfung wurde als T-000186/187 fehlgeschlagen registriert.

Version 2 behält den Random-Ertrag als Diagnose, prüft aber stattdessen, dass (a) eine starke Veränderung zukünftiger Features frühere Ausführungen nicht beeinflusst und (b) Netto- und Bruttoertrag bei `cost_mult=0` übereinstimmen. Beide Exitprofile bestehen diese Checks; die Unit-Tests bestehen mit **3 passed**.

## Daten und Grenzen

- 28 G10-H1-Paare, über den FWBG-Dukascopy-Adapter als Mid-OHLC plus beobachteter stündlicher `S = Ask-Close − Bid-Close` geladen.
- Download: 2006-01-01 bis 2013-12-31 23:00 UTC; ausgewertete Signale: 2007-01-01 bis 2013-12-31. Der Loader schließt Bar-Schlüsse ab 2014-01-01 aus.
- Spread-Modell: kausales rollierendes P75 über 250 Beobachtungen je Londoner Stunde; FWBG-Kostenparameter für Kommission, Slippage und Swap bleiben Annahmen des Pakets.
- Die Datenabdeckung der EUR/USD-Nachbarn lag laut Gate in allen Jahren bei 100 %. Das bedeutet nicht, dass alle 28 Einzelpaare ab 2007 lückenlos verfügbar waren; einige Nebenpaare beginnen später.
- Der 20%-EURCHF-Schocktest bestand; die maximale Änderung von `cs_imp4` war 0,183 und frühere Features blieben unverändert.
- 2014+ und der Holdout wurden nicht geladen. Die Sandbox ist dennoch **nicht K_eff-neutral**: Feature-/Session-Matrix, Exitprofile, Archetypen und Modelle tragen zur Auswahl bei.

## FWBG-Register

- T-000186/187: ursprünglicher Random-Nulltest fehlgeschlagen.
- T-000188/189: korrigierte Preflight-Version, beide Profile bestanden.
- T-000190–201: die 12 tatsächlich evaluierten Modell-/Exitvarianten.
- T-000202: 64-Zellen-Feature-/Session-Diagnose.

## Dateien

- `evotrader-eurusd-20y-stage0-preflight-v2.zip`: korrigierter Quellcode, README und Tests.
- `evotrader_fx20y_stage0_S-0027_preflight-v2_results.zip`: vollständiger Bericht, Fold-/Feature-CSV, Konfiguration und ursprünglicher Preflight-Fehler.

Die 142-MB-Marktdaten liegen privat unter `/home/haex/fwbg/data/evotrader/dukascopy_fx20y_stage0` und sind nicht im ZIP.
