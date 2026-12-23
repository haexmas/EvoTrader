# evotrader-eurusd-20y-stage0

Modulares Upgrade fuer die 20-jaehrige Dukascopy-G10-Historie mit Fokus auf **`EUR/USD` als einzigem Ausfuehrungspaar** (`1.0x` Nominal) und dem **28-Paar-G10-Graphen als exogenem Waehrungsstaerke-Sensor**.

Enthaelt sowohl die gepatchte 20-Jahres-Datenpipeline als auch die **explorative Stufe-0-Sandbox (`2007-01-01` bis `2013-12-31`)**, die alle Daten ab `2014-01-01` (`Dev-OOS` `2014-2025H1` und `Holdout` ab `2025-07`) physisch sperrt.

## Enthaltene Module (`src/evotrader_fx20y/`)

- `tz_sessions.py` – Sommer-/Winterzeit-exakte (`America/New_York` & `Europe/London`) `17:00-NY`-Tages- und `H4`-Klammerung (jeder offene FX-Tag hat exakt 24 H1-Kerzen und 6 H4-Kerzen), vier disjunkte Lokalzeit-Sessions (`S1_ASIA`, `S2_LONDON_OPEN`, `S3_LDN_NY_OVERLAP`, `S4_POST_LONDON_NY`), `17:00-NY`-Swap-Maske und Freitags-Glattstellung (`15:00 NY`).
- `spread_model.py` – Strikt kausales, mitrollendes **250-Tage-Spread-Quantil je lokaler Handelsstunde** (unterstuetzt direkte Spread-/Bid-Ask-Spalten in `EURUSD_HOUR_1.csv` sowie einen Session-gewichteten Fallback auf `.quality.json`).
- `pipeline_20y.py` – Gepatchter 28-Paar-Feature-Store:
  - Einzelpaar-Ausreisser-Kappung (`3 * tanh(z / 3)`) **vor** der Querschnitts-Mittelung gegen Zentralbank-Schocks (`EURCHF` 2015).
  - Kausaler `close_ts`-Join fuer `H4`- und `D1`-Indikatoren (`H4-ATR_14` als groessere `1R`-Barrieren-Basis).
  - Abgeschlossene **Pre-London Asia-Box (`00:00-08:00 London`)** & kausale Intraday-Tagesausdehnung ab `17:00 NY`.
  - Jahresweiser Daten- und Spread-Qualitaetsreport (`coverage_by_year.csv`) + doppelter Schocktest (`EURUSD` MTF + `EURCHF` +20 % Peg-Break).
- `engine_h4atr.py` – `H1`-getakteter `EURUSD`-Simulator mit **`H4`-ATR-Barrieren** mit logarithmisch spiegel-symmetrischer SL/TP/Trailing-Geometrie (`1R = 1.25 * H4_ATR_14`, wahlweise mit Next-Bar-Trailing oder fixem TP), `MaxHold = 96h`; der Preflight prueft kausale Prefix-Invarianz, Nullkosten-Konsistenz, Log-Mirror-Symmetrie und einen separaten driftfreien Zufallsrichtungs-Check.
- `cma_models.py` – Schliesst die Null-Trade-Flucht aus `T-000181..183`: weiche `tanh`-Parametrisierung fuer Schwellen (`theta0 in (0.20, 0.58)`) + wochengeclusterter Trainings-`t`-Score mit glatter quadratischer Mindest-Trade-Rampe. Unterstuetzt **Ein-Session-Fokus** (`London Expansion` / `Post-London Reversion`) sowie das **2-Regime-Session-Gate** (`w_exp` vs. `w_rev`).
- `stage0_sandbox.py` – Fuehrt ausschliesslich auf `2007-01-01 .. 2013-12-31` die Feature-x-Session-IC-Diagnose (Brutto & Netto, Vorzeichenstabilitaet ueber 7 Einzeljahre) und einen internen Sandbox-Walk-Forward (`2010-2013`) fuer die 3 Struktur-Archetypen aus.
  Standardmaessig wird nur `E0_H4_TRAIL` getestet. Der gleichzeitige Zufallsrichtungs-Vergleich verwendet dieselben OOS-Einstiegszeitpunkte und rechnet je Einstieg mit dem Mittel aus Long und Short, also dem exakten Erwartungswert ohne Wuerfelrauschen. Die abgelegten S-0027-Ergebnisse stammen noch von einer einzelnen Zufallsrichtung je Einstieg. Die Go-Huerde umfasst Netto-EV, geclusterte t-Statistik, Excess-EV gegen die Baseline und eine als approximativ markierte DSR.

## Schnellstart

```bash
pip install -e ".[dev]"
pytest
# oder ohne pytest:
python -m unittest discover -s tests -v

# Stufe-0-Sandbox auf deinem lokalen Dukascopy-G10-H1-Datenordner starten:
python scripts/run_stage0_2007_2013.py --data-dir /path/to/dukascopy_g10_h1 --out-dir results/stage0_2007_2013
```
