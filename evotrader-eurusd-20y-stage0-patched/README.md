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

## Ruhephasen und Folgebewegungen

Im Paketverzeichnis mit dem Extra `plot` für die optionalen Diagramme ausführen.

```bash
python -m pip install -e ".[plot]"
python -m evotrader_fx20y.quiet_events EURUSD_bid.csv results/quiet --charts
```

Die H1-Datei enthält UTC-Öffnungszeiten (ISO oder Unix-Millisekunden) und die
Spalten `timestamp,open,high,low,close,volume` oder `T,O,H,L,C,V`.
Die Studie verwendet ausschließlich Kerzen von 2007 bis einschließlich 2013.
Stunden ohne positives Volumen gelten als fehlend. Wochenenden werden übersprungen,
sodass die Bewegung über das Wochenende enthalten sein kann. Eine Datenlücke
innerhalb des Ruhe- oder Folgefensters schließt die Beobachtung aus.

- `windows.csv.gz` enthält alle auswertbaren Zeitpunkte einschließlich Kontrollen.
  `events.csv` enthält pro Konfiguration den ersten Eintritt in eine ruhige Phase
  nach einem auswertbaren, weniger ruhigen Fenster. Bis zum Ende des jeweiligen
  Folgefensters wird kein weiterer Eintritt gewählt. Derselbe Kursverlauf kann
  in mehreren Konfigurationen vorkommen.
- Ruhe bedeutet eine Hoch-Tief-Spanne relativ zum letzten Schlusskurs im unteren
  Fünftel der historischen Verteilung gleich langer Fenster. Referenz sind bis
  zu 1440 H1-, 360 H4- oder 120 D1-Kerzen vor Beginn des Fensters, mindestens
  die Hälfte davon mit gültigen Messungen. Die Fensterlänge gibt den Rückblick
  an, keine garantierte Mindestdauer unter dem Schwellenwert.
- Stark bedeutet eine absolute Schlusskursänderung am Ende des Folgefensters
  ab dem historischen 90. Perzentil gleicher Horizonte. Ein früherer Treffer
  mit Rückkehr unter die Schwelle heißt `reverted`. Gemessen werden Schlusskurse,
  keine Intrabar-Extrema. Ab `end_bp` beginnen die Zukunftsdaten, die für eine
  Vorhersage gesperrt bleiben müssen. `first_hit=0` bedeutet kein Treffer.
- `summary.csv` zeigt alle Jahre zusammen (leeres Jahr) und einzeln. Die
  Vergleichsrate mittelt für jeden zuordenbaren Eintritt die Rate weniger
  ruhiger Fenster im gleichen UTC-Jahr zur gleichen New Yorker Uhrzeit.
  Die Kontrollen können sich überschneiden. Der Vergleich berücksichtigt
  weder Wochentag noch Nachrichten oder weitere Volatilitätsregime.
- `patterns.csv` gruppiert die Schlusskursverläufe ab dem ersten Open,
  normiert durch die Spanne. K-Means lernt pro Konfiguration drei Gruppen
  aus mindestens 30 Eintritten vor 2013. A bis C sind nach dem Endwert
  der Gruppenzentren sortiert. 2013 nutzt die eingefrorenen Zentren.
  `ungrouped` bedeutet zu wenige Beispiele oder verschiedene Verläufe.
  Die Wahl von drei Gruppen ist explorativ. Das Verfahren prüft keine
  statistische Signifikanz. Die PDFs zeigen je Konfiguration alle Eintritte.

### Erster Lauf mit Dukascopy EUR/USD Bid 2012–2013

18 Kombinationen ergaben 2332 Ereigniszeilen. Bei 30 H4-Kerzen Rückblick und
12 H4-Kerzen danach lagen 6 von 45 Bewegungen über der Schwelle, je drei
aufwärts und abwärts. Der Abstand zur Vergleichsgruppe betrug 2012 +1,45
und 2013 +6,67 Prozentpunkte. Bei 72 H1-Kerzen und sechs Folgestunden
wechselte er von −0,89 auf +7,81 Punkte. Die kleine Stichprobe und die
Mehrfachvergleiche erlauben keine Aussage zur Handelbarkeit.

### Abgrenzung der Bausteine

Die Graphify-Suche wurde durch eine Textsuche ergänzt. `quiet_events.run_catalog`
katalogisiert Einzelpaarfenster unabhängig vom 28-Paar-Training in
`run_full_stage0_sandbox`. `stage0_bars` nutzt `build_fx_calendar` und
`aggregate_ny17_htf` und erhält Lücken. `event_windows` und `event_summary`
klassifizieren Kursbewegungen und vergleichen Kontrollfenster, während die
H4-Engine Trades simuliert. `shape_groups` gruppiert Kursverläufe, während
`weekly_cluster_stats` wochenweise Unsicherheit schätzt.
`quiet_charts.event_pages` zeichnet Einzelverläufe statt der Kapitalkurve
von `plot_oos_equity`. Ergänzend zu den DST- und Engine-Tests prüft
`test_quiet_events` mit `test_cutoff_and_incomplete_buckets`,
`test_outcomes_do_not_change_inputs_or_overlap` und
`test_controls_match_year_and_local_hour` die Grenzen der Ereignisstudie,
die Trennung von Eingaben und Ergebnissen sowie die Zuordnung der Kontrollen.
