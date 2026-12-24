# Tasks: Kern und technischer Testlauf

**Input**: [plan.md](plan.md), [spec.md](spec.md), [protocol.md](protocol.md)

## Phase 1: Grundlagen

- [x] T001 Wochenschnitte und Testfenster in `src/evo_trader/perp_pilot/panel.py`
- [x] T002 Universum, Merkmale, Ausstiege und Funding aus Tagesdaten in `src/evo_trader/perp_pilot/daily.py`
- [x] T003 Portfolio und Abrechnung in `src/evo_trader/perp_pilot/portfolio.py`
- [x] T004 Tests mit von Hand nachgerechneten Fällen in `tests/test_perp_pilot_accounting.py`
- [x] T005 Tests zu Zukunftsdaten, Universum und Ausstiegen in `tests/test_perp_pilot_daily.py`

## Phase 2: User Story 1, Aussagekraft (P1)

- [x] T006 [US1] Formelbaum in `src/evo_trader/perp_pilot/formula.py`
- [x] T007 [US1] Evolution in `src/evo_trader/perp_pilot/evolution.py`
- [x] T008 [US1] Eingepflanztes Signal in `src/evo_trader/perp_pilot/planted.py`
- [x] T009 [US1] Tests in `tests/test_perp_pilot_evolution.py`

## Phase 3: User Story 2, Entscheidung (P1)

- [x] T010 [US2] Vier Arme in `src/evo_trader/perp_pilot/arms.py`
- [x] T011 [US2] Statistik in `src/evo_trader/perp_pilot/statistics.py`
- [x] T012 [US2] Gates in `src/evo_trader/perp_pilot/decision.py`
- [x] T013 [US2] Tests in `tests/test_perp_pilot_decision.py`

## Phase 4: User Story 3, Nachvollziehbarkeit (P2)

- [x] T014 [US3] Erfundene Tagesdaten in `src/evo_trader/perp_pilot/synthetic.py`
- [x] T015 [US3] Testlauf mit Wiederholungsprüfung und Zeitmessung in `experiments/perp_pilot_dry_run.py`
- [x] T016 [US3] Gefundene Lücken in `protocol.md` nachtragen

## Reihenfolge

T001 bis T003 vor allem anderen. T006 vor T007, T007 und T011 vor T010, alles vor T015.
