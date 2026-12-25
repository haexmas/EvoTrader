# Feature Specification: Zuverlässigkeit der Formelsuche

**Feature Branch**: `002-formula-search-reliability`

**Created**: 2026-12-24

**Status**: Abgeschlossen am 2026-12-25 mit `UNRELIABLE`. Keine Variante erreichte in Stufe 1 die geforderten 90 von 100 Erkennungen, deshalb entfiel Stufe 2. Evolution wird in diesem Projekt nicht weiter als Signalsucher eingesetzt, und ein weiterer Lauf als Fortsetzung ist nach FR-014 ausgeschlossen.

**Input**: User description: "Methodenstudie nur mit künstlichen Daten: Warum verfehlt die evolutionäre Formelsuche aus 001-perp-formula-pilot ein starkes eingepflanztes Signal zu oft, und lässt sie sich mit wenigen vorab festgelegten Änderungen zuverlässig machen? Eng begrenzt, feste Abbruchregel, keine echten Renditen, keine Fortsetzung der Studie 001. Nur Spezifikation, kein Code, kein Lauf."

## Forschungsfrage

Die Studie 001 endete mit `STOP_NOT_TESTABLE`: Die Suche fand ein starkes eingepflanztes Signal zu selten. Diese Studie klärt zwei Dinge:

1. Woran scheitert die Suche: an der Suche selbst, an der Auswahl der Formel oder am Rauschen der Daten?
2. Findet sie das Signal mit einer von drei vorab festgelegten Änderungen zuverlässig?

Sie sagt nichts darüber, ob es auf echten Märkten ein Signal gibt. Sie endet mit genau einem von vier Ergebnissen:

| Ergebnis | Bedeutung | Folge |
|---|---|---|
| `RELIABLE` | Eine Variante besteht die Bestätigung | Eine neue Studie auf echten Renditen darf vorgeschlagen werden, mit eigener Spezifikation und eigener Freigabe |
| `UNRELIABLE` | Keine Variante besteht | Evolution wird in diesem Projekt nicht weiter als Signalsucher eingesetzt |
| `NOT_DECIDABLE` | Selbst die bekannte Formel besteht den Test zu selten | Der Versuchsaufbau taugt nicht; die Studie endet ohne Urteil über die Suche |
| `INVALID` | Ein technischer Fehler ist nachgewiesen | Korrektur und Neulauf nach FR-018 |

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Die Ursache kennen (Priority: P1)

Als Betreiber will ich wissen, warum die Suche starke Signale verfehlt, damit eine Änderung nicht geraten ist.

**Why this priority**: Ohne Ursache bleibt auch ein gutes Ergebnis unerklärt.

**Independent Test**: Die Zuordnung lässt sich mit erfundenen Zahlen für jede der drei Ursachen prüfen.

**Acceptance Scenarios**:

1. **Given** ein Datensatz ohne Erkennung, **When** die Zuordnung nach FR-008 läuft, **Then** erhält er genau eine der drei Ursachen.
2. **Given** alle 100 Datensätze der Stufe 1, **When** der Bericht geöffnet wird, **Then** nennt er für jede Variante die Zahl der Erkennungen und der Fehlschläge je Ursache.

---

### User Story 2 - Eine eindeutige Entscheidung über die Evolution erhalten (Priority: P1)

Als Betreiber will ich nach einem Durchgang wissen, ob sich weitere Arbeit an der Evolution lohnt.

**Why this priority**: Das ist der Zweck der Studie.

**Independent Test**: Die Entscheidungsregel lässt sich mit erfundenen Erkennungszahlen für jeden Ausgang prüfen.

**Acceptance Scenarios**:

1. **Given** keine Variante erreicht in Stufe 1 mindestens 90 Erkennungen, **When** die Entscheidung gebildet wird, **Then** lautet sie `UNRELIABLE`, und Stufe 2 entfällt.
2. **Given** die gewählte Variante verfehlt in Stufe 2 eine der drei Bedingungen, **When** die Entscheidung gebildet wird, **Then** lautet sie `UNRELIABLE`, ohne Versuch mit einer anderen Variante.
3. **Given** alle drei Bedingungen der Stufe 2 sind erfüllt, **Then** lautet das Ergebnis `RELIABLE`.

### Edge Cases

- **Zwei Varianten gleichauf:** Es gilt die Reihenfolge aus FR-010.
- **Die Basis selbst erreicht 90 Erkennungen:** Dann war Studie 001 vermutlich ein ungünstiger Zufall. Die Basis geht wie jede andere Variante in Stufe 2; das Ergebnis von 001 bleibt bestehen.
- **Die bekannte Formel besteht selbst nicht:** Der Datensatz zählt als nicht erkannt mit der Ursache Rauschen. Er wird weder ersetzt noch entfernt.
- **Eine Suche findet eine andere Formel mit gleicher Wirkung:** Sie zählt als Erfolg, weil die Erkennung nur an den Testwochen gemessen wird.
- **Abbruch während des Laufs:** Eine Wiederholung mit denselben Eingaben und Startwerten ist erlaubt und kein neuer Versuch.

## Requirements *(mandatory)*

### Functional Requirements

#### Daten

- **FR-001**: Grundlage MUST derselbe Entwicklungszeitraum bis 2025-05-19 wie in 001 sein, mit unveränderten Merkmalen und den je Woche unter den Kontrakten vertauschten Renditen (FR-015 und FR-016 in 001). Unvertauschte Renditen MUST NOT ausgewertet werden, auch nicht zum Vergleich. Daten nach dem 2025-05-19 MUST NOT geladen werden.
- **FR-002**: Alle Datensätze MUST aus neuen Zufallszahlen entstehen. Die 20 Datensätze aus 001 MUST NOT verwendet werden. Kein Datensatz der Stufe 1 kommt in Stufe 2 vor.
- **FR-003**: Es gibt zwei eingepflanzte Signale. Jedes MUST wie in 001 so skaliert werden, dass seine bekannte Formel im Mittel seiner Datensätze eine Netto-Sharpe von 3,0 erreicht:
  - Signal A: Rang des Produkts aus 7-Tage-Rendite und 28-Tage-Volatilität, wie in 001
  - Signal B: Rang des Produkts aus 84-Tage-Rendite und Umsatzverhältnis (Merkmale 3 und 7 in 001)

#### Verfahren

- **FR-004**: Universum, Portfolio, Kosten, Testfenster, `RIDGE` und alle Regeln der Evolution MUST aus 001 übernommen werden, soweit FR-005 nichts anderes sagt.
- **FR-005**: Es MUST genau vier Varianten geben:

| Variante | Formeln je Generation | Abzug je Knoten | Zielt auf |
|---|---|---|---|
| `BASE` | 200 | 0,02 | Vergleich, unverändert aus 001 |
| `SELECT` | 200 | 0,10 | Auswahl zu komplizierter Formeln |
| `BUDGET` | 600 | 0,02 | zu kleine Suche |
| `BOTH` | 600 | 0,10 | beides |

- **FR-006**: Ein Datensatz gilt als erkannt, wenn die Suche dort G1 (Netto-Sharpe mindestens 1,5) und G2 (besser als `RIDGE`, p ≤ 0,05) aus 001 besteht.

#### Stufe 1: Ursache und Auswahl

- **FR-007**: Stufe 1 MUST alle vier Varianten auf denselben 100 Datensätzen mit Signal A ausführen. Vor der ersten Suche wird geprüft, ob die bekannte Formel in mindestens 95 davon G1 und G2 besteht. Andernfalls endet die Studie mit `NOT_DECIDABLE`.
- **FR-008**: Jeder nicht erkannte Datensatz MUST genau eine Ursache erhalten. Die erste zutreffende gilt:
  1. **Rauschen:** Auch die bekannte Formel besteht dort G1 und G2 nicht.
  2. **Suche:** Die Erkennung gelingt, wenn jede gefundene Formel mit schlechterer Trainingsbewertung als die bekannte durch die bekannte ersetzt wird. Die Suche hat dann Besseres übersehen.
  3. **Auswahl:** Alle übrigen Fälle. Die Suche hat Formeln gewählt, die im Training mindestens so gut aussahen wie die bekannte, im Test aber schlechter waren.
- **FR-009**: Die Ursachen MUST NOT die Wahl der Variante beeinflussen. Sie erklären das Ergebnis und stehen im Bericht.
- **FR-010**: In Stufe 2 geht die Variante mit den meisten Erkennungen. Bei Gleichstand gilt die Reihenfolge `BASE`, `SELECT`, `BUDGET`, `BOTH`. Hat sie weniger als 90 von 100, MUST die Studie mit `UNRELIABLE` enden.

#### Stufe 2: Bestätigung

- **FR-011**: Stufe 2 MUST genau einmal und nur mit der gewählten Variante laufen, auf je 100 neuen Datensätzen mit Signal A, mit Signal B und ohne Signal.
- **FR-012**: Vor der ersten Suche der Stufe 2 MUST die Prüfung der bekannten Formel aus FR-007 für beide Signale wiederholt werden, mit derselben Schwelle und Folge.
- **FR-013**: Das Ergebnis ist nur dann `RELIABLE`, wenn alle drei Bedingungen erfüllt sind; sonst `UNRELIABLE`:

| Bedingung | Schwelle |
|---|---|
| Signal A erkannt | mindestens 90 von 100 |
| Signal B erkannt | mindestens 90 von 100 |
| Fehlalarm ohne Signal | höchstens 5 von 100 |

#### Grenzen und Dokumentation

- **FR-014**: Nach dem Start der Stufe 1 MUST NOT eine Variante, ein Signal, eine Schwelle oder die Zahl der Datensätze geändert werden. Nach `UNRELIABLE` oder `NOT_DECIDABLE` MUST NOT ein weiterer Lauf mit anderen Einstellungen als Fortsetzung dieser Studie erfolgen.
- **FR-015**: Das Ergebnis von 001 MUST bestehen bleiben. Auch `RELIABLE` erlaubt keinen Hauptlauf von 001 und keinen Veto-Blick.
- **FR-016**: Was diese Spezifikation und das Protokoll von 001 offenlassen, MUST vor dem Start der Stufe 1 schriftlich festgelegt und versioniert sein. Dazu gehören die Zufallszahlen der neuen Datensätze.
- **FR-017**: Die Studie MUST vor dem ersten Lauf im privaten Forschungsregister stehen. Einzelwerte und Bericht bleiben dort. In dieses öffentliche Repository kommt nur der Endstand.
- **FR-018**: `INVALID` ist nur bei einem Verstoß gegen diese Spezifikation zulässig, der unabhängig von der Höhe des Ergebnisses belegt ist. Fehler, verworfener Lauf und Neulauf MUST dokumentiert werden.
- **FR-019**: Der Bericht MUST je Variante und Datensatz Erkennung, Ursache, Netto-Sharpe, p-Wert und Formeln enthalten, dazu Startwerte, Prüfsummen der Eingaben und Laufzeit.

### Key Entities

- **Datensatz**: Vertauschte Renditen mit Signal A, Signal B oder ohne Signal, bestimmt durch eine Zufallszahl.
- **Bekannte Formel**: Die Regel, aus der ein Signal erzeugt wurde; sie ist der Maßstab für die Suche.
- **Variante**: Eine der vier Einstellungen der Suche aus FR-005.
- **Ursache**: Rauschen, Suche oder Auswahl nach FR-008.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Die Studie endet nach einem Durchgang mit genau einem der vier Ergebnisse.
- **SC-002**: 100 % der nicht erkannten Datensätze mit Signal haben genau eine Ursache.
- **SC-003**: Ein Wiederholungslauf liefert dieselben Formeln, Zahlen und dieselbe Entscheidung.
- **SC-004**: Der Betreiber kann die Entscheidung allein anhand des Berichts nachrechnen.
- **SC-005**: Beide Stufen zusammen dauern auf dem vorhandenen Rechner höchstens 8 Stunden.

## Assumptions

- **Künstliche Daten:** Das Vertauschen zerstört jeden echten Zusammenhang zwischen Merkmalen und Renditen, behält aber Schwankungen und Ausreißer des Marktes. Vollständig erfundene Kurse hätten andere Schwankungen; Ergebnisse ließen sich dann nicht auf 001 übertragen.
- **Schwelle 90 von 100:** Eine Suche mit einer wahren Erkennungsrate von 80 % erreicht sie in weniger als 1 % der Fälle, eine mit 95 % in rund 99 %. Bei genau 90 % ist es knapp mehr als die Hälfte. Diese Strenge ist gewollt.
- **Rauschen ist als Hauptursache unwahrscheinlich:** Bei einer wahren Sharpe von 3,0 verfehlt die bekannte Formel G1 rechnerisch in weniger als 1 % der Datensätze.
- **Zwei Signale:** Ein zweites Signal prüft, ob eine Änderung nur zu Signal A passt. Zwei Produktsignale decken trotzdem nicht jede Form ab.
- **Nur starke Signale:** Auch `RELIABLE` belegt nichts für Signale unter einer Sharpe von 3,0. Echte Signale wären vermutlich schwächer.
- **Gleicher Markt:** Alle Datensätze teilen Merkmale und Zeitraum. Die Erkennungsrate gilt für diesen Aufbau, nicht für andere Märkte.
- **Rechenzeit:** Aus den Laufzeiten von 001 ergeben sich im ungünstigsten Fall grob 3 bis 5 Stunden. Das ist eine Schätzung; dreifaches Budget kann mehr oder weniger als dreimal so lange dauern.

## Out of Scope

- Umsetzung und jeder Lauf; sie folgen erst nach Freigabe dieser Spezifikation.
- Jede Auswertung echter Renditen und der Veto-Zeitraum.
- Weitere Varianten, andere Suchverfahren, neue Merkmale und schwächere Signale.
