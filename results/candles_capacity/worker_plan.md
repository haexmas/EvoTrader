# GitHub-Worker · jährliche Trainingsfenster

## Ziel

Den H1-Trainingslauf für die rollenden und wachsenden Fenster parallel ausführen. Die Modellgewichte werden getrennt trainiert; der zweite Rechner bekommt keine Testjahre zur Auswertung. Erst nach Rückgabe und Einfrieren aller 120 Modellzellen wertet der Hauptrechner 2019–2024 aus.

## Zuweisung für Worker 2

- Paare: `NZDUSD,USDCAD`.
- Pro Paar sechs Testjahre (2019–2024) und vier Fenster (3, 5, 10 Jahre, gesamte Vorgeschichte): 48 Modellzellen.
- Die feste Architektur hat 188 Parameter, 128 Kerzen Rückblick, drei Seeds, 36 Generationen und fünf Episoden pro Generation. Das Budget bleibt gleich, obwohl dieser Worker nur zwei Paare bearbeitet.
- Die Seeds hängen von der globalen Paarreihenfolge ab und sind unabhängig davon, welcher Rechner eine Zelle trainiert.
- Die ersten Modelle auf Worker 1 wurden vor der Aufteilung mit allen fünf Paaren trainiert. Der Shard-Runner bewahrt ihre Seeds und den unveränderten Umfang von fünf Episoden pro Generation.
- Worker 1 hat inzwischen alle 48 Zellen für EURUSD/GBPUSD und 24 AUDUSD-Zellen fertig. Außerdem ist `NZDUSD_H1_w3_Y2019` bereits fertig. Diese eine `.npz`- und `.json`-Datei privat nach `raw/regime_models/` auf Worker 2 kopieren; der Runner erkennt sie und überspringt sie. Worker 2 trainiert dadurch genau 47 neue Zellen und hat am Ende die erwarteten 48 NZDUSD/USDCAD-Zellen.

## Daten und Datenschutz

Kursdateien und bestehende Rohdaten bleiben lokal und werden nicht committet. Worker 2 braucht vier lokale Präfixdateien in `raw/`: je Paar H1 bis 2020 und bis Ende 2024. `worker_inputs.json` enthält nur die erwarteten SHA-256-Werte. Der Start bricht bei fehlenden oder abweichenden Dateien ab.

Das GitHub-Repository ist öffentlich. Die Gewichte und sämtliche renditebezogenen Resultate bleiben deshalb in ignorierten lokalen Ordnern; veröffentlicht wird nur der technische Laufbericht. Die Modellgewichte gehen später privat per SSH oder über einen geschützten Dateiaustausch an den Hauptrechner.

## Ausführen

1. Diesen Branch auf dem zweiten Laptop auschecken: `research/regime-window-worker`.
2. Sicherstellen, dass die lokale Python-Umgebung unter `/tmp/evo003` verfügbar ist. Falls sie anderswo liegt, `EVO_PYTHON` setzen. Die passende `filters.so` muss neben der Umgebung liegen oder über `FILTER_LIB` angegeben werden.
3. Die zehn H1-Präfixdateien in `results/candles_capacity/raw/` bereitstellen. Keine Kursdateien zu Git hinzufügen.
4. Vom Projektstamm aus starten:

   ```bash
   PAIRS=NZDUSD,USDCAD \
   bash results/candles_capacity/worker-run.sh
   ```

5. Nach erfolgreichem Abschluss prüfen, dass 48 `.npz`- und 48 `.json`-Dateien unter `results/candles_capacity/raw/regime_models/` liegen. In `worker-2-report.md` Laufzeit, Host, GPU/CUDA-Status und Fehler festhalten. Keine Kennzahlen aus den Testjahren auswerten.
6. Nur `worker-2-report.md` committen und auf diesen Branch pushen. Keine `.npz`-Gewichte, Kursdaten, Testresultate, virtuellen Umgebungen oder Filterbibliotheken veröffentlichen.

## Zusammenführen

Nach dem Worker-Commit überträgt der Hauptrechner die 48 Gewicht-/Metadatenpaare privat in `worker-results/worker-2/`. Seine eigenen Läufe liegen in `raw/regime_models/`. `collect_regime_workers.py` führt private Dateien zusammen und verweigert widersprüchliche Duplikate. Anschließend muss der Bestand genau 120 Gewichte und 120 Metadatendateien enthalten. Erst dann werden Gewichte eingefroren und die Jahresauswertung gestartet.

## Ergebnisgrenzen

Worker 2 meldet Trainingsvollständigkeit und technische Laufbeobachtungen zurück. Er wählt keine Fensterlänge nach Testjahresrendite aus und öffnet keine Testresultate. 2019–2024 sind außerdem bereits in anderen EvoTrader-Forschungszweigen betrachtet worden; die Auswertung bleibt retrospektiv.
