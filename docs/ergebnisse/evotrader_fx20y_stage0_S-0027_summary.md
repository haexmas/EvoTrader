# S-0027: EUR/USD 2007–2013 Stage-0-Test

## Ergebnis

Die Tests aus dem ZIP bestehen synthetisch (**3 passed**). Der echte FWBG-Dukascopy-Schocktest besteht ebenfalls. Der vollständige Stage-0-Lauf erreicht die Feature-/Session-Auswertung und den Walk-Forward jedoch nicht: Beide realen Random-Signal-Preflights schlagen fehl.

- `E0_H4_TRAIL`: mittlerer Bruttoertrag des festen Random-Nulltests **+0,837 bps**, Toleranz **+0,832 bps** (Überschreitung +0,005 bps).
- `E1_H4_FIXED`: **+1,203 bps** gegenüber **+0,886 bps** (Überschreitung +0,317 bps).

Die zwei fehlgeschlagenen Varianten stehen im FWBG-Register als **T-000186** und **T-000187**. Es gab keinen CMA-Lauf, keinen Archetypenvergleich und keine T-000184-Empfehlung.

## Daten

FWBG hatte im 28-Paar-Verzeichnis nur Daten ab 2021; das ältere vollständige EUR/USD-Verzeichnis enthielt kein G10-Korb. Deshalb wurden 28 G10-H1-Paare über den FWBG-Dukascopy-Adapter für 2006-01-01 bis 2013-12-31 23:00 UTC abgerufen. Die Dateien liegen privat unter `~/fwbg/data/evotrader/dukascopy_fx20y_stage0`. `S` enthält pro H1-Bar den ausgerichteten Ask-Close minus Bid-Close in Preiseinheiten. Der Test-Loader sperrte Daten ab 2014-01-01.

Für 2007–2013 meldet der Coverage-Bericht eine vollständige EUR/USD-Reihe und `g10_neighbor_ok_share=100%`; die mittlere P90-Schätzung aus den Stunden-Spreads sank von 1,10–1,39 bps (2007–2008) auf 0,58 bps (2013). Einzelne Nebenpaare starten später als 2006, was in der Jahresabdeckung des G10-Sensors zu berücksichtigen ist.

## Einordnung

Der Preflight testet nicht nur, ob Features vor einem künstlichen Schock unverändert bleiben. Er verlangt zusätzlich, dass ein einzelner fester Satz zufälliger Richtungen im historischen EUR/USD-Pfad einen Bruttoertrag nahe null ergibt. Dieser Nullwert ist bei zeitvariablem Marktdrift und pfadabhängiger Trade-/Exit-Auswahl nicht garantiert. Das knappe Scheitern von E0 kann daher ein fragiler Preflight sein; E1 scheitert deutlicher. Die Grenze sollte nicht bloß erhöht werden. Erst die Nullhypothese bzw. Kontrollkonstruktion korrigieren und erneut registrieren, dann den Walk-Forward starten.

Der Quellcode nennt die Sandbox „K_eff-frei“; die Beschreibung ist nicht belastbar. Die Feature-/Session-Zellen, Exitprofile und Modell-Archetypen werden im Zeitraum 2007–2013 ausgewertet und ausgewählt. Der Zeitraum bleibt zwar vor 2014, aber die Sandbox ist Teil der Modellselektion und gehört in die Trial-/Multiple-Testing-Bilanz.

## Dateien

Das ZIP enthält `sandbox_report.md`, `test_summary.json` und `coverage_by_year_2007_2013.csv`. Es enthält keine Datenpreise oder Trainingsdateien.
