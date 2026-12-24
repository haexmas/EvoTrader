# Implementation Plan: Evolutionspilot auf Krypto-Perpetuals, Kern und technischer Testlauf

**Branch**: `001-pilot-core` | **Date**: 2026-12-24 | **Spec**: [spec.md](spec.md) | **Protokoll**: [protocol.md](protocol.md)

## Summary

Umgesetzt wird der Rechenkern: Merkmale, Portfolio, vier Arme, Evolution, Statistik, Gates und das eingepflanzte Signal. Ein Testlauf mit erfundenen Daten prüft, ob das Protokoll eindeutig umsetzbar ist, und misst die Rechenzeit.

**Nicht enthalten:** Laden echter Daten, Vorprüfung, Hauptlauf, Veto-Blick, Bericht und Registereintrag. Der Testlauf wertet nicht aus, wie gut die Evolution Signale findet. So kann das Ergebnis die Regeln nicht beeinflussen.

## Technical Context

**Language/Version**: Python ≥ 3.10

**Primary Dependencies**: NumPy, Numba (beide vorhanden, keine neuen)

**Storage**: keine; der Testlauf schreibt eine JSON-Datei

**Testing**: pytest

**Project Type**: Bibliothek mit einem Experiment-Skript

**Performance Goals**: Rund 25 Millionen Formelbewertungen (120 vollständige Evolutionen über 7 Fenster und 5 Startwerte) an einem Arbeitstag auf einem Rechner

**Constraints**: Gleiche Startwerte liefern bitgleiche Ergebnisse, unabhängig von der Zahl der Prozesse

**Scale/Scope**: rund 230 Wochen × 60 Kontrakte × 10 Merkmale

## Constitution Check

- Änderung in eigenem Worktree und Branch, Auslieferung über einen PR: erfüllt
- Quelldateien unter 500 Zeilen, Tests in eigenen Dateien: eingeplant
- Keine neue Abhängigkeit, vorhandener Code vorher geprüft: siehe „Reuse“
- Keine lokalen absoluten Pfade, keine Geheimnisse: erfüllt

## UI Building Blocks

Nothing to match: diese Umsetzung hat keine Oberfläche.

## Reuse

- **Reused as it is:** `njit` aus `src/evo_trader/_numba.py` (Numba mit Rückfall auf reines Python).
- **Extended:** nichts.
- **New:** alles im neuen Paket `src/evo_trader/perp_pilot/`. Der vorhandene `GeneticAlgorithmOptimizer` sucht Zahlenvektoren und keine Bäume. Der vorhandene Bootstrap ist nicht zirkulär und gehört zu einem anderen Paket. `backtest.py` rechnet ein einzelnes Instrument ab und kein Portfolio.

## Project Structure

```text
src/evo_trader/perp_pilot/
├── panel.py        # Wochenschnitte, Fenstergrenzen, Vertauschen
├── daily.py        # Tagesdaten → Universum, Merkmale, Wochenrendite
├── portfolio.py    # Positionen, Kosten, Funding, Nettorendite
├── formula.py      # Formelbaum: Erzeugen, Text, Auswerten
├── evolution.py    # Suche je Fenster und Startwert
├── arms.py         # EVO, RIDGE, EQUAL, FUNDING über alle Testfenster
├── statistics.py   # Sharpe, Bootstrap, p-Werte
├── decision.py     # Gates G1 bis G6 und Ergebnis
├── planted.py      # Eingepflanztes Signal
└── synthetic.py    # Erfundene Tagesdaten
experiments/perp_pilot_dry_run.py
tests/test_perp_pilot_*.py
```

**Structure Decision**: Ein Unterpaket im vorhandenen Hauptpaket, damit CI und Installation unverändert bleiben.

## Entwurfsentscheidungen

- **Darstellung der Wochen:** Je Woche höchstens 60 Plätze, nach Symbolname sortiert. Eine stabile Sortierung nach Score löst Gleichstände damit so auf, wie P-17 es verlangt.
- **Darstellung der Formeln:** Präfixfolge aus Ganzzahlen. Sie lässt sich ohne Objekte auswerten und als Schlüssel für bereits bewertete Formeln nutzen.
- **Parallelisierung:** Ein Prozess je Evolution. Jede Evolution hat ihren eigenen Zufallsgenerator, die Reihenfolge der Prozesse ist deshalb egal.

## Teil 2: Studienlauf

**Branch**: `001-pilot-preflight`

Ergänzt werden der Lader für echte Daten und die drei Schritte der Studie. Alle drei Schritte entstehen vor der Vorprüfung, weil das Protokoll danach nicht mehr ergänzt werden darf.

### Reuse

- **Reused as it is:** `build_panel`, `run_evo`, `simple_arm_scores`, `evaluate_gates`, `decide`, `calibrate_strength`.
- **Extended:** `portfolio.py` um `target_weights` für die Gewichtsprüfung. `synthetic_bars` um den letzten Wochentermin, damit Tests den Veto-Zeitraum abdecken. Die Prüfung auf Zukunftsdaten zieht aus dem Testlauf nach `checks.py` und ändert nun auch den Sonntagskurs, der erst nach dem Signal feststeht.
- **New:** `local_data.py`, `checks.py`, `provenance.py`, `study.py` und `experiments/perp_pilot_study.py`. Der vorhandene `load_ohlcv_file` liest eine Datei mit OHLC-Spalten je Instrument und kennt weder Funding noch eine Datengrenze.

### Entwurfsentscheidungen

- **Datengrenze im Lader:** Das Lesen endet bei der ersten Zeile nach dem Zeitraum. Spätere Kurse gelangen nicht in den Prozess.
- **Veto als eigener Schritt:** Er liest seine Daten erst, wenn die Ergebnisdatei des Hauptlaufs alle Gates als bestanden ausweist.
- **Ergebnisse außerhalb des Repositorys:** Die Ausgabedateien werden nicht eingecheckt.
