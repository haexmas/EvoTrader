# evo-trader (v0.3.0 – Forex & Multi-Asset Edition)

Modulares Python-Framework zum Trainieren, Validieren und Analysieren evolutionaerer, diskreter Trading-Agents (`Short = -1`, `Flat = 0`, `Long = +1`) mittels **sep-CMA-ES / Hybrid-CMA-ES (inkl. IPOP-Restarts)** und **Numba-beschleunigter Simulation**.

Dieses Archiv buendelt **den gesamten modularen Programmcode**, **vorkalibrierte Forex- und Krypto-Konfigurationen** sowie **alle methodischen Erkenntnisse, Formeln und Weiterentwicklungsideen** im Ordner `docs/`.

## Was ist neu in v0.3.0 (Forex-Upgrade)?

1. **24/5-Forex-Marktstruktur & UTC-Session-Features (`features/time_sessions.py`):**
   - Zyklische Tageszeit-Kodierung (`sin_hour_utc`, `cos_hour_utc` in `[-1, 1]`), damit Bots London-Open, NY-Overlap und illiquide Asien-/Rollover-Stunden unterscheiden koennen (`16` Inputs gesamt: `11` Preis/Vola/Volumen + `2` Session-Zeit + `3` Eigenzustand).
   - Robuster Umgang mit **Tick-Volumen** und Feeds ohne Volumen (`volume == 0`).
2. **Realistische Forex-Execution-Physik (`engine/fx_costs.py` & `engine/backtest.py`):**
   - Ausführung strikt zu `Open[t+1]` plus ATR-gekoppelte Slippage.
   - **Rollover-Spread-Multiplikator** (z. B. `2.5x` Spread zwischen 21:00 und 23:00 UTC) oder direkte Nutzung einer historischen Broker-`<SPREAD>`-Spalte (aus MetaTrader 4/5).
   - **Overnight-Swap / Carry** zum Rollover-Zeitpunkt inklusive optionalem **3-fach-Mittwochs-Swap** (T+2 Valuta).
   - **Wochenend-Schutz (`flatten_friday_hour_utc`):** Automatisches Glattstellen vor dem Freitags-Close gegen Sonntags-Gaps.
3. **MetaTrader (MT4/MT5) & Multi-Pair Loader (`data/loader.py`, `evaluation/multi_pair.py`):**
   - Erkennt neben Standard-CSV/Parquet automatisch MT4/MT5-Exporte (`<DATE>`, `<TIME>`, `<OPEN>`, `<TICKVOL>`, `<SPREAD>`, Tab- oder Komma-separiert).
   - Unterstuetzt **Multi-Pair-Training** (z. B. gemeinsames Training auf `EURUSD`, `GBPUSD`, `USDJPY` gegen Paar-spezifisches Overfitting).
4. **Co-evolvierte Hysterese & IPOP-Restarts (`policies/mlp.py`, `evaluation/walk_forward.py`):**
   - Die Schaltschwelle (`deadband`) kann optional als eigenes Gen direkt von CMA-ES mit-evolviert werden (`evolve_deadband = true`).
   - Optionale **IPOP-Restarts** verdoppeln bzw. erhoehen die Population bei Stagnation automatisch.

## Wissensbasis & Dokumentation (`docs/`)

- `docs/01_konzept_und_neuroevolution.md` – Warum Neuroevolution bei diskreten Signalen funktioniert & Overfitting-Gefahren.
- `docs/02_features_und_mathematische_fitness.md` – Alle 16 stationaeren Features & die 4-stufige Fitness-Mathematik im Detail.
- `docs/03_cma_es_und_optimierung.md` – `sep-CMA-ES` vs. Voll-Matrix, Xavier-Skalierung, IPOP-Restarts & Multi-Seed-Ensembles.
- `docs/04_forex_spezifika_und_praxis_leitfaden.md` – Spread-zu-ATR-Verhaeltnis, Sessions, Rollover, Swaps, Parameter-Kalibrierung & Diagnose-Playbook.
- `docs/05_roadmap_und_ideen.md` – Ausbaustufen (Multi-Pair-Baskets, Regime-Filter, ATR-Hard-Stops, Paper-Trading-Bridge).
- `docs/06_kostenbewusstes_ranking.md` – Mehrere Maerkte vergleichen und nur handeln, wenn die Prognose die Kosten uebersteigt.
- `docs/ergebnisse/` – Ergebnisberichte der abgeschlossenen Studien.

## Schnellstart

```bash
pip install -e ".[dev]"

# Alle Kausalitaets-, Buchhaltungs- und Forex-Tests ausfuehren
pytest
# oder ohne pytest nur mit der Python-Standardbibliothek:
python -m unittest discover -s tests -v

# Forex H1 Walk-Forward-Benchmark starten (nutzt 24/5 FX-Generator, solange kein CSV-Pfad gesetzt ist)
evo-trader --config configs/forex_majors_1h.toml
```

## Daten aus fwbg verwenden

fwbg-Dukascopy-CSV-Dateien (`T,O,H,L,C,V`) koennen direkt als `data.path` oder
`data.extra_train_paths` in einer EvoTrader-Konfiguration angegeben werden. Der
Loader liest die UTC-Zeitstempel und normalisiert die fwbg-Spalten intern. Wenn
neben der CSV eine Datei mit gleichem Namen und der Endung `.quality.json`
liegt, wird deren `spread_p90` als fixer halber Spread je Order verwendet,
sofern die CSV selbst keine Spread-Spalte enthaelt. Das ist ein konservativer
Gesamtwert, keine historische Spread-Zeitreihe pro Kerze. Eine bekannte
Brokerkommission kann separat als `execution.commission_rate` pro Order
angegeben werden; `fee_rate` bleibt der All-in-Fallback, wenn kein Datensatz-
Spread vorliegt. Spread-, Swap- und Kalenderereignisse werden am naechsten
Open-Fill ausgerichtet.

```toml
[data]
path = "/path/to/fwbg/data/dukascopy/datasource/EURUSD_HOUR_1.csv"
extra_train_paths = ["/path/to/fwbg/data/dukascopy/datasource/GBPUSD_HOUR_1.csv"]
```

Enthalten die Dateien Spreads in Pips oder Points und haben die Paare verschiedene
Pip-Groessen, gib mit `extra_train_pip_sizes` einen Wert je Zusatzpaar an, zum
Beispiel `[0.0001, 0.01]` fuer `GBPUSD` und `USDJPY`. Passt die Pip-Groesse nicht
zu einem G10-Paar, bricht der Loader ab. Stehen die Kerzen in Broker-Serverzeit
statt in UTC, setze `server_timezone` (zum Beispiel `"NY+7"`).

## Ergebnisse & trainierte Gewichte exportieren

```bash
# Speichert OOS-Equity-Kurve (.csv) und das letzte validierte Ensemble (.npy)
evo-trader --config configs/forex_majors_1h.toml --export-dir results/fx_h1

# Optional: Equity- & Drawdown-Chart plotten (pip install matplotlib)
python scripts/plot_oos_equity.py --csv results/fx_h1/oos_equity_curve.csv

# Optional (Windows mit MetaTrader 5): Historie inkl. Broker-Spread direkt exportieren
python scripts/export_mt5_forex_utc.py --symbol EURUSD --timeframe H1 --bars 25000 --server-timezone NY+7
```
