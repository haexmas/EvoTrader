# Tasks: Zuverlässigkeit der Formelsuche

**Input**: [plan.md](plan.md), [spec.md](spec.md), [protocol.md](protocol.md)

## Phase 1: Vorhandenen Code erweitern

- [x] T001 `SearchSettings` in `src/evo_trader/perp_pilot/evolution.py`, Aufrufer in `arms.py` und `experiments/perp_pilot_dry_run.py`
- [x] T002 Bekannte Formel als Parameter in `src/evo_trader/perp_pilot/planted.py`
- [x] T003 Erkennung, technische Prüfungen und Ablaufregeln aus 001 in `decision.py`, `checks.py` und `provenance.py` bereitstellen
- [x] T004 Nachweis, dass die Suche mit den Werten aus 001 dieselben Formeln und Bewertungen liefert

## Phase 2: User Story 1, Ursache (P1)

- [x] T005 [US1] Ursachen und Stufe 1 in `src/evo_trader/perp_pilot/reliability.py`

## Phase 3: User Story 2, Entscheidung (P1)

- [x] T006 [US2] Wahl der Variante und Stufe 2 in `src/evo_trader/perp_pilot/reliability.py`
- [x] T007 [US2] Kommandozeile in `experiments/formula_search_reliability.py`
- [x] T008 Tests in `tests/test_formula_search_reliability.py`
- [x] T009 Rechenzeit auf erfundenen Daten messen

## Phase 4: Studie ausführen

- [x] T010 Studie im privaten Forschungsregister eintragen (FR-017)
- [x] T011 Stufe 1 ausführen: `UNRELIABLE`
- [x] T012 Stufe 2 ausführen, falls eine Variante mindestens 90 Erkennungen erreicht: entfällt
- [x] T013 Bericht nach FR-019 schreiben (liegt im privaten Forschungsregister)
