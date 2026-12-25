# Studie ausführen

Die Studie ist mit `UNRELIABLE` beendet. Die Befehle dienen nur noch dazu, Stufe 1 nachzurechnen.

**Voraussetzungen:** Python 3.10 oder neuer; alle Befehle laufen im Wurzelverzeichnis des Repositorys. Alle Änderungen müssen eingecheckt sein, und die Studie muss im privaten Register stehen (FR-017).

```bash
python -m pip install -e ".[dev]"
python -m pytest tests -k "perp_pilot or reliability"
python -m experiments.formula_search_reliability stage1 --development DATEN --exchange-info LISTE --register-id S-NNNN --output stage1.json
python -m experiments.formula_search_reliability stage2 --development DATEN --exchange-info LISTE --stage1 stage1.json --output stage2.json
```

`DATEN` und `LISTE` sind dieselben Eingaben wie in der [Anleitung zu 001](../001-perp-formula-pilot/quickstart.md). `S-NNNN` ist die Nummer im Register.

**Erwartung:** Stufe 1 schreibt je Variante die Zahl der Erkennungen und die Ursachen der Fehlschläge. Ist `outcome` dort `null`, darf Stufe 2 folgen. Jeder andere Wert beendet die Studie. Stufe 2 liefert `RELIABLE`, `UNRELIABLE` oder `NOT_DECIDABLE`.

**Dauer:** Gemessen am 2026-12-24 auf erfundenen Daten mit 12 Prozessen und daraus hochgerechnet: Stufe 1 knapp 2 Stunden, Stufe 2 je nach Variante gut eine halbe bis 2,7 Stunden.
