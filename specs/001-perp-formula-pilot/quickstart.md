# Technischen Testlauf ausführen

Der Testlauf nutzt nur erfundene Daten und beantwortet zwei Fragen: Rechnet der Kern richtig und wiederholbar, und wie lange dauert die Studie?

**Voraussetzungen:** Python 3.10 oder neuer; alle Befehle laufen im Wurzelverzeichnis des Repositorys.

```bash
python -m pip install -e ".[dev]"
python -m pytest tests -k perp_pilot
python -m experiments.perp_pilot_dry_run --output dry_run.json
```

**Erwartung:** Alle Prüfungen in `checks` sind `true`, der Prozess endet mit Code 0. `timing` enthält die hochgerechnete Dauer der ganzen Studie.

**Gemessen am 2026-12-24:** alle Prüfungen bestanden. Eine vollständige Evolution dauerte 6,3 Sekunden mit 12 Prozessen, die ganze Studie mit 120 davon also rund 13 Minuten.

# Studie ausführen

Jeder Schritt läuft einmal und nur, wenn der vorige bestanden ist. `DATEN` enthält `px/` und `funding/` mit einer CSV-Datei je Kontrakt, `LISTE` ist die archivierte Antwort von Binance auf `exchangeInfo`. Alle Änderungen müssen eingecheckt sein.

```bash
python -m experiments.perp_pilot_study preflight --development DATEN --exchange-info LISTE --output preflight.json
python -m experiments.perp_pilot_study main --development DATEN --exchange-info LISTE --preflight preflight.json --register-id S-NNNN --output main.json
python -m experiments.perp_pilot_study veto --development DATEN --exchange-info LISTE --main main.json --veto VETODATEN --output veto.json
```

Ist `outcome` in der Ergebnisdatei `null`, darf der nächste Schritt folgen. Jeder andere Wert beendet die Studie.
