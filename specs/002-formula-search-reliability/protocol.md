# Protokoll: Zuverlässigkeit der Formelsuche

Dieses Dokument legt fest, was [spec.md](spec.md) offenlässt (FR-016). Es gilt ab dem Start der Stufe 1 unverändert. Alles Übrige regelt das [Protokoll von 001](../001-perp-formula-pilot/protocol.md); dessen Punkte heißen P-01 bis P-42.

## Datensätze

- **Z-01 Zufallszahlen:** Die Vertauschung nutzt den Generator aus P-38 mit der Zahlenfolge 20261224, 5, Gruppe, Datensatz 1 bis 100. Gruppe 1 ist Stufe 1, Gruppe 2 Signal A, Gruppe 3 Signal B und Gruppe 4 ohne Signal in Stufe 2.
- **Z-02 Signale:** Der Aufschlag folgt P-36. Für Signal B tritt das Produkt der Merkmale 3 und 7 an die Stelle des Produkts der Merkmale 1 und 4.
- **Z-03 Skalierung:** Jede Gruppe mit Signal erhält ihr eigenes k nach P-37, bestimmt auf ihren 100 Datensätzen.

## Suche

- **Z-04 Startwerte:** Die Evolution nutzt in allen Varianten und Datensätzen die Startwerte aus P-38. Selektion, Variation und Auswahl folgen P-18 bis P-25, auch bei 600 Formeln je Generation.
- **Z-05 Vergleich mit `RIDGE`:** `RIDGE` wird je Datensatz einmal gelernt und gilt für alle Varianten. Das trifft auch auf Datensätze ohne Signal zu.

## Bekannte Formel und Ursachen

- **Z-06 Bekannte Formel:** Sie wird auf den 176 Testwochen genauso abgerechnet und gegen `RIDGE` geprüft wie die Suche.
- **Z-07 Trainingsbewertung:** Für den Vergleich in FR-008 wird die bekannte Formel je Testfenster auf demselben Training und mit demselben Abzug je Knoten bewertet wie die Suche der Variante. Ersetzt wird nur bei echt schlechterer Bewertung. Danach wird der Score wie gewohnt aus fünf Formeln je Testfenster gebildet.
- **Z-08 Ohne Signal:** Für Fehlalarme wird keine Ursache bestimmt.

## Ablauf

- **Z-09 Technische Prüfungen:** Nach der Prüfung der bekannten Formel in Stufe 1 laufen die Prüfungen aus FR-017 der Studie 001 auf dem ersten Datensatz vor dem Einpflanzen des Signals. Scheitert eine, lautet das Ergebnis `INVALID`.
- **Z-10 Gleicher Stand:** Beide Stufen laufen auf demselben Commit und mit denselben Eingabedaten, belegt durch Prüfsummen. Ergebnisdateien werden nicht überschrieben.
- **Z-11 Anzeige während des Laufs:** Gezeigt werden nur der Fortschritt und die Laufzeit, keine Zwischenergebnisse.
