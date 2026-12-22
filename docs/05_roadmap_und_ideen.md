# 5. Weiterfuehrende Ideen & Ausbau-Roadmap

Sobald dein erster Walk-Forward-Benchmark auf echten `EUR/USD`- und `USD/JPY`-H1-Daten steht, bieten diese fuenf Erweiterungen erfahrungsgemaess das groesste Potenzial:

## 1. Cross-Pair-Training („Universal Major Policy“)
Da alle 16 Inputs komplett dimensionslos sind, kannst du in `configs/forex_majors_1h.toml` unter `extra_train_paths` mehrere verwandte Paare hinterlegen (z. B. Hauptdatensatz `EURUSD_H1.csv`, Zusatz-Trainingsdaten `GBPUSD_H1.csv` und `AUDUSD_H1.csv`).
- In jeder Generation zieht `walk_forward.py` dann Episoden quer ueber alle hinterlegten Paare.
- Ein Gewichtssatz ueberlebt nur, wenn seine Logik (z. B. London-Open-Ausbruch nach enger Asien-Range) auf mehreren Waehrungspaaren gleichzeitig funktioniert – ein starker Filter gegen Zufallstreffer.

## 2. Kontinuierliches Positions-Sizing oder Teil-Skalierung (`{-1, -0.5, 0, +0.5, +1}`)
Statt rein binaerer Vollauslastung kann die Ausgabeschicht entweder 5 diskrete Stufen schalten oder die Position mit der Softmax-Konfidenz skalieren (z. B. halbe Position bei moderatem Signal, volle Position nur bei deutlichem Logit-Abstand und normaler Volatilitaet `ATR_14 / ATR_100 <= 1.5`).

## 3. Makro-/News-Blackout-Maske (High-Impact Events)
Im Devisenhandel entstehen die groessten Slippage-Ausreisser rund um Zinsentscheide (FED, EZB, BoJ), US-Arbeitsmarktdaten (NFP, erster Freitag im Monat 13:30 UTC) und US-Inflationsdaten (CPI).
- Dank der vorberechneten `force_flat_mask` in `engine/fx_costs.py` laesst sich spaeter problemlos ein Wirtschaftskalender-CSV einlesen, das 30 Minuten vor bis 30 Minuten nach Red-Flag-News keine Neueinstiege zulaesst.

## 4. Multi-Timeframe-Kontext (H1 + D1-Regime)
Zwei zusaetzliche stationaere Features aus dem uebergeordneten Tageschart (z. B. `ATR`-normierter Abstand zum `D1-EMA_20` und `D1-Volatilitaets-Regime`), streng kausal vom Vortages-Close gemappt, helfen Intraday-Bots oft dabei, nicht permanent gegen dominante Zentralbank-Trends anzukaufen.

## 5. Schlanke Paper-Trading-Bruecke (Live-Shadow-Mode)
Bevor echtes Kapital riskiert wird, sollte das exportierte `ensemble_weights.npy` eines Walk-Forward-Folds mindestens 6 bis 12 Wochen im Live-Demo-Betrieb (z. B. via Python-`MetaTrader5`-Package, OANDA-REST-API oder Interactive Brokers `ib_async`) mitlaufen. Vergleiche dabei jede Woche die Live-Fills und real gezahlten Spreads Kerze fuer Kerze mit der Backtest-Simulation desselben Zeitraums.
