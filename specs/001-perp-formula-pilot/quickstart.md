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

Die Studie ist mit `STOP_NOT_TESTABLE` beendet. Die Befehle dienen nur noch dazu, die Vorprüfung nachzurechnen.

Jeder Schritt läuft einmal und nur, wenn der vorige bestanden ist. Alle Änderungen müssen eingecheckt sein.

**Eingaben:**

- `DATEN`: Ordner mit `px/` und `funding/`, darin je Kontrakt eine gleichnamige CSV-Datei, etwa `px/BTCUSDT.csv` und `funding/BTCUSDT.csv`. Kopfzeilen sind genau `date,c,v` (Tag, Schlusskurs, Volumen) und `time,rate` (Zeitpunkt, Funding-Satz). Zeiten sind UTC und aufsteigend.
- `LISTE`: die archivierte Antwort von Binance auf `exchangeInfo`.
- `S-NNNN`: Nummer der Studie im privaten Register. Der Eintrag muss vor dem Hauptlauf bestehen (FR-024); das Programm prüft nur das Format der Nummer.
- `VETODATEN`: Ordner wie `DATEN` für die Zeit ab dem 2025-05-19. Er wird erst nach bestandenen Gates vervollständigt und gelesen (P-40).

```bash
python -m experiments.perp_pilot_study preflight --development DATEN --exchange-info LISTE --output preflight.json
python -m experiments.perp_pilot_study main --development DATEN --exchange-info LISTE --preflight preflight.json --register-id S-NNNN --output main.json
python -m experiments.perp_pilot_study veto --development DATEN --exchange-info LISTE --main main.json --veto VETODATEN --output veto.json
```

Fehlen im Veto-Schritt Kontrakte, bricht er vor der Auswertung ab und nennt sie. Dann die Daten bei der Börse nachladen. Nur was dort weder über die Schnittstelle noch im Archiv zu bekommen ist, wird mit `--unavailable AAAUSDT BBBUSDT` angegeben.

Ist `outcome` in der Ergebnisdatei `null`, darf der nächste Schritt folgen. Jeder andere Wert beendet die Studie.
