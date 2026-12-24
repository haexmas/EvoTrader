# Implementation Plan: Zuverlässigkeit der Formelsuche

**Branch**: `002-formula-search-reliability` | **Date**: 2026-12-24 | **Spec**: [spec.md](spec.md) | **Protokoll**: [protocol.md](protocol.md)

## Summary

Die Suche aus 001 wird einstellbar. Darauf setzen zwei Stufen auf: vier Varianten auf 100 Datensätzen, dann die Bestätigung der besten auf 300 neuen. Der Lauf selbst gehört nicht zu dieser Umsetzung.

## Technical Context

**Language/Version**: Python ≥ 3.10

**Primary Dependencies**: NumPy, Numba (beide vorhanden, keine neuen)

**Storage**: je Stufe eine JSON-Datei außerhalb des Repositorys

**Testing**: pytest

**Project Type**: Bibliothek mit einem Experiment-Skript

**Performance Goals**: beide Stufen zusammen höchstens 8 Stunden (SC-005)

**Constraints**: Gleiche Startwerte liefern gleiche Ergebnisse, unabhängig von der Zahl der Prozesse. Die Suche mit den Werten aus 001 bleibt bitgleich.

**Scale/Scope**: 700 Suchläufe über je 7 Testfenster und 5 Startwerte

## Constitution Check

- Änderung in eigenem Worktree und Branch, Auslieferung über einen PR: erfüllt
- Quelldateien unter 500 Zeilen, Tests in eigenen Dateien: erfüllt
- Keine neue Abhängigkeit, vorhandener Code vorher geprüft: siehe „Reuse“
- Keine lokalen absoluten Pfade, keine Geheimnisse, keine privaten Ergebnisse: erfüllt

## UI Building Blocks

Nothing to match: diese Umsetzung hat keine Oberfläche.

## Reuse

- **Reused as it is:** `build_panel`, `permute_returns`, `evaluation_windows`, `load_development_bars`, `evaluation_returns`, `evo_scores`, `learn_ridge`, `linear_arm_scores`, `write_once`, `clean_commit`.
- **Extended:**
  - `evolution.py`: Größe der Suche und Abzug je Knoten als `SearchSettings`, Standard sind die Werte aus 001. Betrifft `arms.py` und den Testlauf von 001.
  - `planted.py`: bekannte Formel als Parameter, Standard ist Signal A
  - `decision.py`: Erkennung nach G1 und G2 als `detection`, bisher in `study.py`
  - `checks.py`: technische Prüfungen als `technical_checks`, bisher in `study.py`
  - `provenance.py`: Prüfung von Vorgängerdatei, Eingabedaten und Registernummer, bisher im Skript von 001
- **New:** `reliability.py` mit beiden Stufen, Varianten und Ursachen sowie `experiments/formula_search_reliability.py`. `study.py` ist an vier Arme, sechs Gates und den Veto-Blick gebunden und passt nicht auf mehrere Varianten.

## Entwurfsentscheidungen

- **Ein Prozess je Datensatz und Variante:** Das lastet die Kerne besser aus als ein Prozess je Evolution, weil kein Schritt auf den langsamsten wartet.
- **Bekannte Formel zuerst:** Sie und `RIDGE` werden für alle Datensätze berechnet, bevor die erste Suche beginnt. So kostet `NOT_DECIDABLE` nur Minuten.
