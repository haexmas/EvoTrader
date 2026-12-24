# Feature Specification: Evolutionspilot auf Krypto-Perpetuals

**Feature Branch**: `001-perp-formula-pilot`

**Created**: 2026-12-24

**Status**: Abgeschlossen am 2026-12-24 mit `STOP_NOT_TESTABLE`. Die Vorprüfung fand das eingepflanzte Signal in weniger als den geforderten 16 von 20 Datensätzen. Es gab keinen Lauf auf echten Renditen, und ein weiterer Lauf als Fortsetzung ist nach FR-022 ausgeschlossen.

**Input**: User description: "Vorregistrierte Pilotstudie: Evolution kleiner lesbarer Formeln für ein wöchentliches marktneutrales Long/Short-Ranking auf Krypto-Perpetuals, mit Ridge-, Gleichgewichts- und Permutations-Kontrollen und festen Abbruchregeln. Nur Spezifikation, kein Code, kein Testlauf."

## Forschungsfrage

Findet evolutionäre Suche auf einem breiten Universum ein handelbares Signal, das einfache Verfahren auf denselben Daten nicht finden?

Die Studie endet mit genau einem von vier Ergebnissen:

| Ergebnis | Bedeutung | Folge |
|---|---|---|
| `GO_FORWARD` | Alle Gates und der Veto-Blick bestanden | Nur ein Forward-Test ohne Kapital wird erlaubt |
| `STOP_EVOLUTION` | Ein Gate oder der Veto-Blick ist verfehlt | Evolution wird in diesem Projekt nicht weiter als Signalsucher eingesetzt |
| `STOP_NOT_TESTABLE` | Das Verfahren findet selbst ein eingepflanztes Signal nicht zuverlässig | Kein Lauf auf echten Renditen |
| `INVALID` | Ein technischer Fehler ist nachgewiesen | Korrektur und Neulauf nach FR-023 |

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Prüfen, ob der Versuch aussagekräftig ist (Priority: P1)

Als Betreiber will ich vor dem Blick auf echte Ergebnisse wissen, ob das Verfahren ein vorhandenes Signal fände. Sonst wäre ein negatives Ergebnis wertlos.

**Why this priority**: Dieser Schritt verbraucht keine echten Daten und kann die Studie früh beenden.

**Independent Test**: Läuft vollständig auf Renditen, deren Bezug zu den Merkmalen zerstört und durch ein bekanntes Signal ersetzt wurde.

**Acceptance Scenarios**:

1. **Given** 20 Datensätze mit eingepflanztem Signal nach FR-016, **When** die Evolution darauf läuft, **Then** besteht sie in mindestens 16 davon G1 und G2; andernfalls lautet das Ergebnis `STOP_NOT_TESTABLE`.
2. **Given** stark veränderte Daten nach einem Stichtag, **When** Merkmale und Positionen neu berechnet werden, **Then** ändert sich kein Wert bis zu diesem Stichtag.

---

### User Story 2 - Eine eindeutige Entscheidung erhalten (Priority: P1)

Als Betreiber will ich nach einem einzigen Lauf eine Entscheidung, die aus vorab festgelegten Zahlen folgt und nicht aus nachträglicher Deutung.

**Why this priority**: Das ist der Zweck der Studie.

**Independent Test**: Die Entscheidungsregel lässt sich mit erfundenen Kennzahlen für jeden Gate-Ausgang prüfen.

**Acceptance Scenarios**:

1. **Given** alle Gates G1 bis G6 sind bestanden, **When** der Veto-Blick ebenfalls besteht, **Then** lautet das Ergebnis `GO_FORWARD`.
2. **Given** genau ein Gate ist knapp verfehlt, **When** die Entscheidung gebildet wird, **Then** lautet sie `STOP_EVOLUTION`, ohne Ermessensspielraum.
3. **Given** ein Gate ist verfehlt, **When** die Studie endet, **Then** wurden die Daten des Veto-Zeitraums nicht geladen.

---

### User Story 3 - Das Ergebnis nachvollziehen (Priority: P2)

Als Betreiber will ich die gefundenen Formeln lesen und die Zahlen reproduzieren können.

**Why this priority**: Eine unverständliche Formel lässt sich im Forward-Test kaum beurteilen.

**Independent Test**: Ein zweiter Lauf mit gleichen Eingaben und Startwerten erzeugt dieselben Formeln und Kennzahlen.

**Acceptance Scenarios**:

1. **Given** ein abgeschlossener Lauf, **When** der Bericht geöffnet wird, **Then** enthält er jede ausgewählte Formel in lesbarer Form, alle Arme, alle Gates und die Prüfsummen der Eingaben.

### Edge Cases

- **Delisting während der Haltewoche:** Die Position wird zum letzten verfügbaren Kurs nach FR-001 geschlossen; Funding zählt bis dahin. Der Kontrakt darf nicht rückwirkend entfernt werden.
- **Datenlücke am Handelstag:** Ein bereits gehaltener Kontrakt wird zum nächsten verfügbaren Kurs geschlossen. Gibt es bis zur Datengrenze aus FR-002 keinen, gilt der letzte Kurs davor. Für neue Positionen zählt nur, was zum Signalzeitpunkt bekannt war.
- **Weniger als 40 zulässige Kontrakte:** In dieser Woche wird nicht gehandelt; sie zählt mit Rendite null, abzüglich der Kosten für das Schließen.
- **Gleiche Formelwerte:** Gleichstände werden nach dem Symbolnamen aufgelöst.
- **Konstante oder ungültige Formel:** Sie erhält die schlechteste Bewertung und wird nie ausgewählt.
- **Kontrakte ohne Kursdaten:** Sie werden vor dem Lauf gezählt und namentlich im Bericht genannt.

## Requirements *(mandatory)*

### Functional Requirements

#### Daten und Zeitgrenzen

- **FR-001**: Die Studie MUST ausschließlich Tageskurse, Volumen und Funding der USDT-Perpetuals von Binance nutzen, einschließlich später eingestellter Kontrakte. Kontrakte auf Aktien, Rohstoffe, Währungen und andere Basiswerte außerhalb von Krypto sind ausgeschlossen; maßgeblich ist die Einordnung der Börse. Ein Tag ohne Handelsvolumen MUST als Tag ohne Kurs gelten, auch wenn die Quelle dort einen Schlusskurs oder Funding führt.
- **FR-002**: Vor dem Veto-Blick MUST jede Haltewoche spätestens am 2025-05-19 um 00:00 UTC enden. Spätere Daten dürfen vorher nicht geladen werden.
- **FR-003**: Das Universum MUST jeden Montag neu gebildet werden: die 60 Kontrakte mit dem höchsten Median des täglichen Dollarumsatzes (Schlusskurs × Stückvolumen) über 30 Tage. Bedingung sind mindestens 90 Tage Historie, ein Median von mindestens 5 Mio. USD und Handelsvolumen am letzten Tag vor dem Signalzeitpunkt.
- **FR-004**: Universum und Merkmale MUST ausschließlich Daten bis Sonntag 00:00 UTC nutzen. Gehandelt wird Montag 00:00 UTC, also 24 Stunden später.

#### Portfolio und Kosten

- **FR-005**: Jeder Arm MUST aus seinem Score dasselbe Portfolio bilden: oberstes Fünftel long, unterstes Fünftel short, innerhalb jeder Seite gleich gewichtet, 50 % des Kapitals je Seite, Haltedauer eine Woche. Ein höherer Score bedeutet long. Ist die Zahl der Kontrakte nicht durch fünf teilbar, wird die Größe jeder Seite abgerundet.
- **FR-006**: Die Nettorendite MUST Kursgewinne, gezahltes und erhaltenes Funding sowie 10 bp Kosten je Seite auf jede Gewichtsänderung enthalten. Der Stressfall rechnet mit 20 bp.

#### Arme

- **FR-007**: Alle lernenden Arme MUST dieselben zehn Merkmale nutzen, jeweils als Querschnittsrang auf −1 bis +1:
  1. Rendite über 7 Tage
  2. Rendite über 28 Tage
  3. Rendite über 84 Tage
  4. Volatilität der Tagesrenditen über 28 Tage
  5. Funding-Summe über 7 Tage
  6. Funding-Summe über 28 Tage
  7. Umsatz der letzten 7 Tage im Verhältnis zum 28-Tage-Mittel
  8. Median des Dollarumsatzes über 30 Tage
  9. Abstand zum höchsten Schlusskurs der letzten 28 Tage
  10. Beta zum Bitcoin-Perpetual über 60 Tage
- **FR-008**: Die Studie MUST genau vier Arme vergleichen:

| Arm | Beschreibung |
|---|---|
| `EVO` | Evolutionär gefundene Formeln |
| `RIDGE` | Lineare Regression auf die marktbereinigte Rendite der Folgewoche; Regularisierung nur im Training aus 1, 10, 100, 1.000 und 10.000 gewählt |
| `EQUAL` | Gleichgewichtetes Mittel der zehn Merkmale; Vorzeichen jeweils aus der mittleren Rangkorrelation im Training |
| `FUNDING` | Feste Regel ohne Lernen: hohe 7-Tage-Funding-Summe short, niedrige long |

- **FR-009**: Formeln MUST aus höchstens 9 Knoten bestehen. Zulässig sind die zehn Merkmale, die Konstanten −1, −0,5, 0,5 und 1 sowie Addition, Subtraktion, Multiplikation, Minimum, Maximum, Betrag und Vorzeichenwechsel.
- **FR-010**: Je Trainingsfenster MUST die Evolution mit 5 festen Startwerten, 200 Formeln je Generation und 30 Generationen laufen. Der Score von `EVO` ist das Mittel der Ränge der fünf besten Formeln, eine je Startwert.
- **FR-011**: Die Bewertung im Training MUST so lauten: Trainingswochen in vier zusammenhängende, möglichst gleich lange Blöcke teilen; Mittelwert der vier Netto-Sharpe-Werte minus die Hälfte ihrer Standardabweichung minus 0,02 je Knoten.

#### Auswertung

- **FR-012**: Die Studie MUST sieben zeitlich geordnete Testfenster nutzen: die Halbjahre 2022H1 bis 2024H2 sowie 2025 bis zur letzten Haltewoche ab 2025-05-12. Zusammen sind das 176 Testwochen.
- **FR-013**: Das Training MUST jeweils am 2020-12-07 beginnen und mit jedem Testfenster länger werden. Die letzte Haltewoche vor dem Testfenster MUST ausgelassen werden.
- **FR-014**: Sharpe-Werte MUST aus wöchentlichen Nettorenditen berechnet und mit √52 auf das Jahr hochgerechnet werden. Intervalle und Differenztests MUST einen Block-Bootstrap mit 4-Wochen-Blöcken und 10.000 Ziehungen verwenden.
- **FR-015**: Der Permutationstest MUST die vollständige Evolution über alle Testfenster 99-mal auf vertauschten Daten wiederholen. Je Woche werden die Renditen der Folgewoche samt Funding zufällig unter den zulässigen Kontrakten vertauscht, die Merkmale bleiben unverändert. Der p-Wert ist (1 + Anzahl der Permutationen mit mindestens gleich hoher Sharpe) / 100.

#### Vorprüfung

- **FR-016**: Vor jeder Auswertung echter Renditen MUST die Vorprüfung 20 Datensätze mit eingepflanztem Signal nutzen. Grundlage sind nach FR-015 vertauschte Renditen. Dazu kommt ein Aufschlag proportional zum Rang des Produkts aus Merkmal 1 und Merkmal 4. Er wird einmal so skaliert, dass die Regel mit bekannter Formel im Mittel der Datensätze eine Netto-Sharpe von 3,0 erreicht.
- **FR-017**: Die Vorprüfung MUST außerdem bestätigen: keine Wirkung zukünftiger Daten auf frühere Werte, Netto gleich Brutto (Kursgewinne plus Funding) bei Kosten null, Summe der Gewichte null nach jeder Umschichtung und identische Ergebnisse bei Wiederholung. Scheitert einer dieser Punkte, ist das ein technischer Fehler nach FR-023; echte Renditen dürfen erst nach bestandener Wiederholung ausgewertet werden.
- **FR-018**: Scheitert die Erkennung nach User Story 1, MUST die Studie mit `STOP_NOT_TESTABLE` enden. Suchbudget, Merkmale oder Schwellen dürfen dann nicht angepasst werden.

#### Entscheidung

- **FR-019**: `EVO` MUST alle sechs Gates auf den zusammengefügten Testwochen bestehen:

| Gate | Bedingung |
|---|---|
| G1 Handelbarkeit | Netto-Sharpe mindestens 1,5 |
| G2 Mehrwert | Mittlere Nettorendite höher als bei `RIDGE`, gepaart, einseitig p ≤ 0,05 |
| G3 Kein Suchglück | Permutationstest p ≤ 0,05 |
| G4 Einfache Regeln geschlagen | Netto-Sharpe höher als bei `EQUAL` und bei `FUNDING` |
| G5 Kosten | Mittlere Nettorendite im Stressfall größer als null |
| G6 Breite | Mittlere Nettorendite in mindestens drei der vier Zeiträume 2022, 2023, 2024 und 2025 positiv und auch ohne die besten 9 Wochen positiv |

- **FR-020**: Nur wenn G1 bis G6 bestanden sind, MUST genau ein Veto-Blick folgen. Er wertet alle 78 vollständigen Haltewochen aus, von der ersten mit Beginn am 2025-05-19 bis zur letzten mit Ende am 2026-11-16, mit den Formeln des letzten Trainingsfensters und ohne Neutraining.
- **FR-021**: Der Veto-Blick MUST bei einer mittleren Nettorendite von null oder darunter zu `STOP_EVOLUTION` führen. Ein Bestehen ist kein unabhängiger Beleg, weil dieser Zeitraum aus früheren Studien teilweise bekannt ist.
- **FR-022**: Nach einem `STOP`-Ergebnis MUST NOT ein weiterer Lauf mit anderen Merkmalen, Fenstern, Budgets oder Schwellen als Fortsetzung dieser Studie erfolgen.
- **FR-023**: `INVALID` ist nur bei einem Verstoß gegen diese Spezifikation zulässig, der unabhängig von der Höhe des Ergebnisses belegt ist. Der Fehler, der verworfene Lauf und der Neulauf MUST dokumentiert werden.

#### Dokumentation

- **FR-024**: Vor dem ersten Lauf auf echten Renditen MUST die Studie im privaten Forschungsregister mit unveränderten Regeln eingetragen sein. Alle vier Arme und der Veto-Blick werden als Versuche gezählt, auch erfolglose.
- **FR-025**: Der Bericht MUST alle Arme, Gates, Intervalle, Formeln, Startwerte, Ausschlüsse und Prüfsummen der Eingabedaten enthalten. Abweichungen von dieser Spezifikation MUST dort benannt sein.
- **FR-026**: Rohdaten und Ergebnisse früherer privater Studien MUST NOT in dieses öffentliche Repository gelangen.
- **FR-027**: Was diese Spezifikation offen lässt, MUST vor dem Start der Vorprüfung schriftlich festgelegt und versioniert sein und danach unverändert bleiben. Dazu gehören mindestens: Selektion, Kreuzung, Mutation und Startwerte der Evolution, das Auswahlkriterium der Regularisierung und die Marktbereinigung bei `RIDGE`, Bootstrap-Variante und Berechnung des p-Werts für G2, die Bezugsgröße für Gewichtsänderungen sowie die Zuordnung von Funding, das genau zum Handelszeitpunkt anfällt. Diese Festlegungen stehen in [protocol.md](protocol.md).

### Key Entities

- **Kontrakt**: Ein Perpetual mit Tageskursen, Volumen, Funding und Handelszeitraum.
- **Wochenschnitt**: Zulässige Kontrakte eines Montags mit Merkmalen und Rendite der Folgewoche.
- **Formel**: Lesbarer Ausdruck mit Startwert, Trainingsfenster, Knotenzahl und Trainingsbewertung.
- **Arm**: Verfahren, das jedem Kontrakt einen Score zuweist.
- **Entscheidung**: Eines der vier Ergebnisse mit den Werten aller Gates.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Die Studie endet nach höchstens einem gültigen Hauptlauf mit genau einem der vier Ergebnisse.
- **SC-002**: Das Verfahren erkennt das eingepflanzte Signal in mindestens 16 von 20 Datensätzen, bevor echte Renditen ausgewertet werden.
- **SC-003**: Ein Wiederholungslauf liefert dieselben Formeln, Kennzahlen und dieselbe Entscheidung.
- **SC-004**: 100 % der ausgeführten Arme und Datenblicke sind im Forschungsregister auffindbar.
- **SC-005**: Der Betreiber kann jede Gate-Entscheidung allein anhand des Berichts nachrechnen.

## Assumptions

- **Teststärke:** Bei 176 Wochen wird eine wahre Sharpe von 1,5 in rund 87 % der Fälle als größer null erkannt (einseitig 5 %, unabhängige Wochen). G1 verlangt aber einen gemessenen Wert von 1,5. Eine Strategie mit genau dieser wahren Stärke besteht G1 deshalb nur in etwa der Hälfte der Fälle. Diese Strenge ist gewollt.
- **Stärke des eingepflanzten Signals:** Bei einer wahren Sharpe von 2,0 bestünde selbst die bekannte Formel G1 nur in rund 82 % der Datensätze; die Vorprüfung würde dann oft zufällig scheitern. Deshalb gilt 3,0. Die Vorprüfung belegt damit nur, dass starke nichtlineare Signale gefunden werden. Schwache Signale kann die Studie übersehen.
- **Vorwissen:** Der Entwicklungszeitraum wurde in früheren Studien teilweise ausgewertet. Er ist kein unberührter Test. Die einfache Funding-Regel ist deshalb ein Pflichtvergleich, und nur ein Forward-Test kann ein Signal bestätigen.
- **Daten:** Ein lokaler Bestand mit 492 Kontrakten liegt vor; 9 Kursdateien sind leer. Eine Zählung ohne Blick auf Renditen ergab ab Januar 2022 stets mindestens 123 Kontrakte, die die Bedingungen aus FR-003 erfüllen. Das Universum von 60 ist damit in allen Testwochen gefüllt. Im Training sind es in sechs Wochen um den Jahreswechsel 2020/21 weniger, aber nie unter 50. Eingestellte Kontrakte laufen im Bestand teils mit eingefrorenem Kurs und Volumen null weiter; ohne die Volumenregeln aus FR-001 und FR-003 kämen sie 20-mal als Scheinposition ins Universum.
- **Kosten:** 10 bp je Seite sind eine Annahme und keine Messung. Marktwirkung, Nachschusspflichten und das Ausfallrisiko der Börse sind nicht modelliert.
- **Rechenzeit:** Die 99 Permutationen bestimmen den Aufwand. Er wird in der Vorprüfung gemessen; das Budget darf danach nicht gekürzt werden.

## Out of Scope

- Umsetzung, Datenabruf und jeder Lauf; sie folgen erst nach Freigabe dieser Spezifikation.
- Der Forward-Test. Er braucht vorab eigene Regeln, mindestens 52 Wochen und kein echtes Kapital.
- Neuronale Netze, weitere Merkmale, andere Haltedauern und andere Anlageklassen.
