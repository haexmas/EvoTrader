# Auswertungsprotokoll: Evolutionspilot auf Krypto-Perpetuals

**Created**: 2026-12-24

**Gehört zu**: [spec.md](spec.md), erfüllt FR-027

Dieses Protokoll legt fest, was die Spezifikation offen lässt. Mit dem Merge gelten die Werte als festgelegt; sie wurden vor jedem Lauf mit echten Renditen gewählt und nicht an Ergebnissen abgestimmt. Ein technischer Testlauf mit erfundenen Daten hat nur Lücken aufgedeckt und die Rechenzeit gemessen. Bei einem Widerspruch gilt die Spezifikation. Zeigt die Umsetzung eine weitere Lücke, wird sie vor dem Start der Vorprüfung hier ergänzt, danach nicht mehr.

## Zeit und Preise

- **P-01 Kurszeitpunkt:** Der Schlusskurs eines Tages gilt für 00:00 UTC des Folgetages. Der Handelskurs für Montag 00:00 UTC ist also der Schlusskurs vom Sonntag, der letzte Kurs für Merkmale der vom Samstag.
- **P-02 Historie:** Für die 90 Tage aus FR-003 zählen nur Tage mit Handelsvolumen. Der Median des Dollarumsatzes in FR-003 folgt P-15; ist er nicht berechenbar, ist der Kontrakt nicht zulässig.
- **P-03 Krypto-Kontrakte:** Ausgeschlossen sind Kontrakte, die Binance als `TRADIFI_PERPETUAL` führt. Kontrakte auf Krypto-Indizes bleiben zulässig. Die Liste wird mit Abrufdatum archiviert. Eingestellte Kontrakte, die Binance nicht mehr führt, gelten als Krypto-Kontrakte, sofern ihre Kontraktart nicht anders belegt ist. Binance vergibt Kürzel eingestellter Kontrakte neu. Der Ausschluss gilt deshalb erst ab dem Listungstag, den die Börse für den `TRADIFI_PERPETUAL` nennt; frühere Tage unter demselben Kürzel gehören zum alten Krypto-Kontrakt.
- **P-04 Zuordnung zu Zeiträumen:** Eine Haltewoche gehört zu dem Halbjahr und Kalenderjahr, in dem sie beginnt.
- **P-05 Kein Einstiegskurs:** Fehlt am Montag der Kurs eines neu ausgewählten Kontrakts, bleibt sein Anteil eine Woche lang in Bar, ohne Kosten und ohne Ersatz. Er hat in dieser Woche keine Rendite und zählt nicht zur Zielgröße nach P-26. Die Prüfung „Summe der Gewichte null“ aus FR-017 gilt für die Zielgewichte vor solchen Ausfällen.

## Funding

- **P-06 Zeitstempel:** Funding-Zeitpunkte werden auf die nächstgelegene volle Stunde gerundet, weil die Quelle Abweichungen von Millisekunden enthält. Hat ein Handelstag keinen Funding-Eintrag, gilt Funding null; der Bericht nennt diese Tage.
- **P-07 Zahlung zum Handelszeitpunkt:** Funding um Montag 00:00 UTC gehört zur endenden Haltewoche. Eine Haltewoche umfasst alle Zahlungen nach dem Einstieg bis einschließlich zum Ausstieg.
- **P-08 Betrag:** Jede Zahlung ist die Rate mal dem Positionsgewicht beim Einstieg. Bei positiver Rate zahlt long, short erhält. Die Kursänderung innerhalb der Woche wird dabei vernachlässigt, weil nur Tageskurse vorliegen.

## Rendite und Kosten

- **P-09 Wochenrendite:** Summe aus Gewicht × (Kursrendite − Funding-Summe) minus Kosten, bezogen auf das Kapital zu Wochenbeginn. Der Verlust ist auf 100 % begrenzt; nach einem Totalverlust sind alle weiteren Wochenrenditen null.
- **P-10 Gewichtsänderung:** Bezugsgröße ist das durch Kursbewegungen verschobene Gewicht am Ende der Vorwoche, geteilt durch 1 + Nettorendite der Vorwoche. Die Kosten sind der Kostensatz mal der Summe der absoluten Abweichungen vom neuen Zielgewicht. Sie zählen zur neuen Woche.
- **P-11 Anfang und Ende:** Jede Auswertung beginnt in Bar und schließt am Ende alle Positionen; beides kostet. Die sieben Testfenster bilden eine durchgehende Reihe ohne zwischenzeitliche Schließung. Das Training ist ebenfalls eine durchgehende Reihe, die erst danach in Blöcke geteilt wird.
- **P-12 Ausstieg ohne Kurs am Montag:** Fehlt der Kurs zum geplanten Ausstieg, gilt der erste Kurs der folgenden 7 Tage. Gibt es auch dort keinen, gilt der Kontrakt als eingestellt, und es zählt der letzte Kurs davor. Rendite und Funding bis zu diesem Kurs gehören zur endenden Woche. Die Schließung kostet den Kostensatz mal dem verschobenen Gewicht und zählt zur laufenden Woche. Der Erlös bleibt bis zum nächsten Montag in Bar.
- **P-13 Stressfall:** Dieselben Positionen werden mit 20 bp neu abgerechnet. Es wird nichts neu gelernt.

## Merkmale

- **P-14 Berechnung:** Alle Fenster enden am Sonntag um 00:00 UTC. Renditen sind einfache Renditen, Standardabweichungen haben den Nenner n − 1. Das Verhältnis in Merkmal 7 teilt zwei Tagesmittel. Eine Tagesrendite gibt es nur, wenn beide Tage einen Kurs haben. Merkmal 9 ist Kurs / Höchstkurs − 1. Merkmal 10 ist die Steigung einer linearen Regression mit Achsenabschnitt auf die Tagesrenditen des Bitcoin-Perpetuals; für dieses selbst ist sie 1.
- **P-15 Fehlende Werte:** Tage ohne Kurs entfallen aus der Berechnung. Für einen Anfangskurs gilt der letzte Kurs davor. Fehlen mehr als 25 % der Tage eines Fensters, ist das Merkmal nicht berechenbar und erhält den Rang 0.
- **P-16 Rang:** Bei n berechenbaren Kontrakten ist der Wert 2 × (Rang − 1) / (n − 1) − 1, Gleichstände erhalten den mittleren Rang. Das gilt auch für die Ränge der Formelwerte in `EVO`.
- **P-17 Auswahl bei gleichem Score:** Sortiert wird nach Score absteigend, dann nach Symbolname aufsteigend.

## Evolution

- **P-18 Darstellung:** Eine Formel ist ein Baum. Jedes Merkmal, jede Konstante und jede Rechenoperation zählt als ein Knoten.
- **P-19 Startpopulation:** 200 Bäume nach „ramped half-and-half“ mit Tiefe 1 bis 4 (ein einzelnes Merkmal hat Tiefe 1), jede Tiefe gleich oft und je zur Hälfte nach „full“ und „grow“. Bei „grow“ ist jede Stelle oberhalb der größten Tiefe mit 50 % ein Blatt. Blätter sind zu 80 % Merkmale und zu 20 % Konstanten, innerhalb jeder Gruppe und bei den Operationen gleich wahrscheinlich. Bäume mit mehr als 9 Knoten werden neu gezogen. Die Startpopulation ist die erste der 30 Generationen.
- **P-20 Selektion:** Turnier mit 5 zufällig gezogenen Formeln, Ziehung mit Zurücklegen. Bei gleicher Bewertung gilt die Reihenfolge aus P-24. Die 2 besten verschiedenen Formeln gehen unverändert in die nächste Generation.
- **P-21 Variation:** Jede weitere Formel entsteht durch genau eine Operation:

| Operation | Anteil | Beschreibung |
|---|---|---|
| Kreuzung | 70 % | Ein zufälliger Teilbaum wird durch einen zufälligen Teilbaum einer zweiten Turniersiegerin ersetzt |
| Teilbaum-Mutation | 20 % | Ein zufälliger Teilbaum wird durch einen neuen Baum nach P-19 ersetzt; Tiefe 1 bis 3 und „full“ oder „grow“ sind gleich wahrscheinlich |
| Punkt-Mutation | 10 % | Ein zufälliger Knoten wird durch einen anderen gleicher Stelligkeit ersetzt; Blätter nach den Anteilen aus P-19 |

- **P-22 Größengrenze:** Hat das Ergebnis mehr als 9 Knoten, wird dieselbe Operation mit derselben ersten Turniersiegerin bis zu 10-mal neu gezogen. Danach wird die erste Turniersiegerin unverändert übernommen.
- **P-23 Ungültige Formel:** Ungültig ist eine Formel, die in einer gehandelten Trainingswoche für alle Kontrakte denselben Wert oder einen nicht endlichen Wert liefert, oder bei der ein Block keine Streuung der Renditen hat. Ihre Bewertung ist minus unendlich.
- **P-24 Auswahl je Startwert:** Gewählt wird die beste gültige Formel aus allen 30 Generationen. Bei gleicher Bewertung entscheidet die kleinere Knotenzahl, dann die alphabetische Reihenfolge der Textform.
- **P-25 Bewertung:** Die Standardabweichung der vier Block-Sharpe-Werte in FR-011 hat den Nenner n − 1. Lassen sich die Wochen nicht gleich aufteilen, erhalten die früheren Blöcke je eine Woche mehr.

## Vergleichsarme

- **P-26 Zielgröße:** `RIDGE` und `EQUAL` lernen auf Kursrendite minus Funding-Summe der Folgewoche, abzüglich des ungewichteten Mittels aller Kontrakte des Universums in derselben Woche. Funding ist enthalten, damit beide dasselbe Ziel haben wie `EVO`.
- **P-27 `RIDGE`:** Kleinste Quadrate mit Strafterm α × Summe der quadrierten Koeffizienten, ohne Achsenabschnitt. Jede Kontraktwoche hat gleiches Gewicht, die Merkmale werden nicht weiter skaliert.
- **P-28 Wahl der Regularisierung:** Die vier Blöcke aus FR-011 dienen der Kreuzvalidierung: Drei Blöcke lernen, der vierte bewertet. Der bewertende Block ist eine eigene Auswertung nach P-11. Eine nicht berechenbare Sharpe schließt das α aus. Im Lernteil entfallen die Wochen direkt neben dem bewertenden Block. Gewählt wird das α mit dem höchsten Mittelwert der vier Netto-Sharpe-Werte minus der Hälfte ihrer Standardabweichung, bei Gleichstand das größere. Danach wird auf dem ganzen Trainingsfenster neu gelernt. Eine Bewertung auf den Lerndaten selbst würde immer die schwächste Regularisierung begünstigen.
- **P-29 `EQUAL`:** Das Vorzeichen folgt dem Mittel der wöchentlichen Rangkorrelationen nach Spearman. Bei genau null ist es positiv.
- **P-30 `FUNDING`:** Der Score ist der negative Rang von Merkmal 5.

## Statistik

- **P-31 Sharpe:** Mittelwert durch Standardabweichung (Nenner n − 1) der Wochenrenditen mal √52. Nicht gehandelte Wochen zählen mit.
- **P-32 Bootstrap:** Zirkulärer Block-Bootstrap: Blöcke aus 4 aufeinanderfolgenden Wochen, wobei auf die letzte Woche wieder die erste folgt. So ist jede Woche gleich wahrscheinlich. Die Ziehung wird auf die ursprüngliche Länge gekürzt. Intervalle sind die 2,5-%- und 97,5-%-Quantile.
- **P-33 G2:** Grundlage sind die Wochendifferenzen `EVO` minus `RIDGE`. Sie werden auf den Mittelwert null verschoben und neu gezogen. Der p-Wert ist (1 + Anzahl der Ziehungen mit mindestens dem gemessenen Mittelwert) / 10.001.
- **P-34 G3:** Teststatistik ist die Netto-Sharpe von `EVO` über alle 176 Testwochen. Eine Permutation tauscht je Woche Kursrendite, Funding-Summe, Ausstieg nach P-12 und fehlenden Einstiegskurs nach P-05 gemeinsam, in Trainings- und Testwochen.
- **P-35 Kein Runden:** Alle Gates werden mit ungerundeten Werten entschieden.

## Eingepflanztes Signal

- **P-36 Aufschlag:** Zur vertauschten Kursrendite jeder Kontraktwoche wird k × u addiert. u ist der Rang des Produkts nach P-16. Die Kursrendite wird nach unten bei −100 % begrenzt. Der Aufschlag gilt in Trainings- und Testwochen.
- **P-37 Skalierung:** Ein gemeinsames k für alle 20 Datensätze wird per Intervallhalbierung bestimmt, bis die mittlere Netto-Sharpe der bekannten Formel über die 176 Testwochen um höchstens 0,01 von 3,0 abweicht. Das geschieht vor dem ersten Evolutionslauf der Vorprüfung.

## Zufallszahlen

- **P-38 Erzeugung:** Verwendet wird der Generator PCG64 von NumPy, gespeist aus `SeedSequence` mit den folgenden Zahlenfolgen. Die Versionen aller Bibliotheken stehen im Bericht.

| Zweck | Zahlenfolge |
|---|---|
| Evolution | 20261224, 1, Testfenster 1 bis 7, Startwert 1 bis 5 |
| Permutationen für G3 | 20261224, 2, Permutation 1 bis 99 |
| Vertauschung in der Vorprüfung | 20261224, 3, Datensatz 1 bis 20 |
| Bootstrap | 20261224, 4 |

- **P-39 Gleiche Startwerte:** Die Evolution nutzt in Hauptlauf, Permutationen und Vorprüfung dieselben Startwerte. Jede Kennzahl beginnt den Bootstrap mit einem neuen Generator, damit alle dieselben Ziehungen verwenden.

## Veto-Blick

- **P-40 Daten:** Der Veto-Zeitraum setzt die Tagesdaten der Entwicklung ab dem 2025-05-19 fort. Merkmale und Historie nutzen deshalb auch frühere Tage. Kurse gelten bis zum Schlusskurs vom 2026-11-15, dem letzten Ausstieg. Vorhanden sein müssen alle Kontrakte, die am 2025-05-18 noch gehandelt wurden, und alle Krypto-Perpetuals der archivierten Börsenliste, die bis zu diesem Ausstieg am 2026-11-15 mindestens 90 Tage gelistet waren, also auch erst nach dem 2025-05-18 gelistete. Fehlende werden nach bestandenen Gates und vor der Auswertung bei der Börse nachgeladen, aus der Schnittstelle oder dem Archiv. Liefert keine der beiden etwas, bleibt der Kontrakt ohne Kurs, es gilt P-12, und der Bericht nennt ihn.
- **P-41 Auswertung:** Der Score ist das Mittel der Ränge der fünf Formeln aus Testfenster 7. Die 78 Wochen bilden eine eigene Auswertung nach P-11 mit 10 bp Kosten.

## Ablauf

- **P-42 Reihenfolge:** Vorprüfung, Hauptlauf und Veto-Blick laufen auf demselben Commit und mit denselben Eingabedaten, belegt durch Prüfsummen über die verwendeten Zeilen. Jeder Schritt schreibt eine Ergebnisdatei, die nicht überschrieben wird; nicht definierte Kennzahlen stehen dort als `null`. Der Veto-Blick hält vor der Auswertung seine Eingaben neben dem Ergebnis des Hauptlaufs fest. Danach ist nur noch die Wiederholung mit denselben Eingaben möglich, etwa nach einem Abbruch; sie liefert dasselbe Ergebnis und ist kein zweiter Blick. Eine technische Korrektur nach FR-023 beginnt wieder mit der Vorprüfung.
