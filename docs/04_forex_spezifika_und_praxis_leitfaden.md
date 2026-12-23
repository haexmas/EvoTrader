# 4. Forex-Spezifika & Praxis-Leitfaden fuer erste echte Datenlaeufe

## 1. Warum Forex anders kalibriert werden muss als Krypto oder Aktien

Auf den ersten Blick wirken Forex-Kosten winzig: Auf einem guten ECN/RAW-Konto kostet ein `EUR/USD`-Roundturn (Spread + Kommission) oft nur **0,8 bis 1,5 Pips** ($\approx 0{,}7$ bis $1{,}4\text{ bps}$ pro einfacher Order, also rund 8x weniger als typische Krypto-Taker-Fees).

Gleichzeitig ist aber auch die **ungehebelte Schwankungsbreite (ATR)** der grossen Waehrungspaare um den Faktor **4x bis 6x kleiner**:
- Eine typische H1-Kerze im `EUR/USD` hat oft nur **10 bis 18 Pips** Spanne ($\approx 0{,}09\,\%$ bis $0{,}17\,\%$).
- Auf M1- oder M5-Charts macht ein Spread von 1,2 Pips bereits **20 % bis 50 % einer gesamten Kerzenspanne** aus – dort verbrennen diskrete Bots nach echten Kosten fast zwangslaeufig Geld.
- **Empfehlung fuer den Start:** Beginne auf **H1 (1-Stunden-Kerzen)** oder maximal **M30 / M15** auf den liquidesten Majors: **`EUR/USD`**, **`USD/JPY`** und **`GBP/USD`**.

## 2. Vier Forex-Fallen, die `evo-trader` v0.2 direkt abbildet

### A. Intraday-Sessions (Tokio vs. London vs. New York)
Waehrend Krypto keinen festen Banken-Handelstag kennt, wird der Devisenmarkt stark von institutionellen Handelszeiten gepraegt:
- **00:00–07:00 UTC (Asien):** Auf `EUR/USD` und `GBP/USD` meist engere Handelsspannen und haeufigere Mean-Reversion.
- **07:00–16:00 UTC (London Open & London/NY-Overlap):** Hoechstes Volumen, engste Spreads, nachhaltigste Trend-Ausbrueche.
- Durch `use_time_features = true` erhaelt das Netz `sin_hour_utc` und `cos_hour_utc` und kann Richtungs- und Volatilitaetssignale abhaengig von der aktiven Session gewichten.

### B. Rollover-Spread-Ausweitung (21:00–23:00 UTC)
Zwischen dem New-York-Close (17:00 EST) und dem Tokio-Start ziehen sich viele Banken-Quotes kurz zurueck. Selbst auf ECN-Konten weiten sich Spreads in dieser Stunde oft auf das **2- bis 5-Fache** aus.
- Wenn dein CSV aus MetaTrader 5 eine echte `<SPREAD>`-Spalte mitbringt, nutzt `use_dataset_spread = true` automatisch den historischen Spread jeder Kerze (umgerechnet ueber `pip_size` bzw. Point-Groesse).
- Fehlt eine Spread-Spalte oder liegt nur ein fester `spread_p90` aus `.quality.json` vor, multipliziert `rollover_spread_mult = 2.5` die Kosten zwischen `rollover_start_hour_utc = 21` und `rollover_end_hour_utc = 23`, sodass die Evolution lernt, genau in dieser illiquiden Stunde nicht unnoetig umzuschichten.

### C. Overnight-Swaps / Carry & Mittwochs-3x-Swap
Wer Forex-Positionen ueber `swap_hour_utc = 22` haelt, zahlt oder verdient die Zinsdifferenz der beiden Waehrungen (abzueglich Broker-Markup). Wegen der T+2-Abwicklung im Spot-FX wird am Mittwochabend (`triple_swap_weekday = 2`) ueblicherweise der dreifache Tagesswap fuer das Wochenende gebucht. Ueber `swap_long_daily` und `swap_short_daily` fliessen diese Haltekosten direkt in jede Episode ein.

### D. Wochenend-Gaps (Freitagabend bis Sonntagabend)
Politische Ereignisse am Wochenende koennen am Sonntag um 22:00 UTC zu Kursluecken fuehren, bei denen Stop-Orders erst deutlich schlechter greifen. Fuer Intraday-Strategien stellt `flatten_friday_hour_utc = 20` offene Positionen am Freitagabend automatisch glatt.

## 3. Kalibrierung der Fitness-Schwellen (`eps0` und `d_tol`) auf 1x FX-Nominal

Die Simulation rechnet intern auf **ungehebeltem 1x-Nominal** (ohne Margin-Hebel, da ein Hebel $L$ Rendite und Drawdown schlicht linear skaliert).
- Ein monatlicher Drawdown von `1.5 %` ungehebelt (`~160 Pips` im `EUR/USD`) entspricht bei einem ueblichen **10x-Kontohebel bereits 15 % Konto-Drawdown**.
- Deshalb liegen `eps0 = 0.005` (`0.5 %`) und `d_tol = 0.015` (`1.5 %`) in `configs/forex_majors_1h.toml` bewusst um den Faktor ~3–4 niedriger als im Krypto-Setup (`0.02` / `0.05`).

## 4. Datenbeschaffung & Datenformat (MT5 / Dukascopy / CSV)

`evo_trader.data.loader.load_ohlcv_file` akzeptiert sowohl klassische CSV/Parquet-Dateien als auch direkte **MetaTrader-4/5-Historienexporte** (Tab- oder Komma-getrennt):
- Automatisch erkannte Spalten: `open`, `high`, `low`, `close`, `volume` / `<tickvol>`, optional `timestamp` oder getrennt `<date>` + `<time>`, sowie optional `<spread>` (in Punkten, skaliert mit `point_size`) oder `spread_bps`.
- **Wichtig:** Achte beim Export historischer Forex-Daten auf eine **einheitliche Zeitzone** (idealerweise durchgehend **UTC**, z. B. aus Dukascopy oder OANDA), damit Session-Stunden und Freitags-Close exakt sitzen. MT5 liefert Kerzen in Broker-Serverzeit, auch ueber die Python-API. Gib die Zeitzone dann beim Export mit `--server-timezone` oder beim Laden mit `data.server_timezone` an, aber nicht an beiden Stellen. Zeitstempel mit eigener Zeitzonenangabe (`Z`, `+02:00`) rechnet der Loader nicht noch einmal um. Ueblich ist `"NY+7"`; pruefe es am Volumensprung zum London-Open.

## 5. Diagnose-Playbook nach dem ersten echten Walk-Forward-Lauf

| Symptom im Log | Typische Ursache im Forex | Empfohlene Anpassung in der `.toml` |
|---|---|---|
| **`Trades` fast `0`, `P_min` bleibt hoch** | Spread + Slippage zu hoch fuer den Zeitrahmen oder `deadband` zu gross | Von M15 auf H1 wechseln, `deadband` auf `0.03` senken oder `lambda_min` auf `3.5` anheben |
| **Brutto positiv, Netto nach Kosten negativ** | Zu haeufige Richtungswechsel an Session-Uebergaengen | `evolve_deadband = true` aktivieren, `tau_free` auf `0.04` senken, `lambda_l1` leicht erhoehen |
| **Hohe `Val Fit`, aber OOS-Folds stark negativ** | Netz lernt Eigenheiten eines einzelnen Jahres / Paares auswendig | `n_hidden` von `12` auf `8` reduzieren, `lambda_w` auf `0.03` erhoehen und 2–3 verwandte Paare in `extra_train_paths` aufnehmen |
| **Starke Streuung zwischen einzelnen Folds** | Einzelne Seeds konvergieren in unterschiedliche lokale Optima | `n_seeds` von `3` auf `5` erhoehen und `ensemble_size = 5` nutzen |
