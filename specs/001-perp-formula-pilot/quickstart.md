# Technischen Testlauf ausführen

Der Testlauf nutzt nur erfundene Daten und beantwortet zwei Fragen: Rechnet der Kern richtig und wiederholbar, und wie lange dauert die Studie?

```bash
python -m pip install -e ".[dev]"
python -m pytest tests -k perp_pilot
python -m experiments.perp_pilot_dry_run --output dry_run.json
```

**Erwartung:** Alle Prüfungen in `checks` sind `true`, der Prozess endet mit Code 0. `timing` enthält die hochgerechnete Dauer der ganzen Studie.

**Gemessen am 2026-12-24:** alle Prüfungen bestanden. Eine vollständige Evolution dauerte 6,3 Sekunden mit 12 Prozessen, die ganze Studie mit 120 davon also rund 13 Minuten.
