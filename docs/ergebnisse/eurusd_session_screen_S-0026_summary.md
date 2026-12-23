# S-0026 / T-000185 — EUR/USD Stage-0-Session- und Feature-Screen

## Ergebnis

Der diagnostische Screen umfasst 5.100 H1-Signalbars aus 2022 und 28 Kombinationen aus sieben Features und vier UTC-Zeitfenstern. Je Kombination gibt es nur **eine Zelle mit positivem geschätztem Netto-Ertrag**: `d1_slope` im Fenster 17–20 UTC mit +2,775 bps. Das wochenweise geclusterte 95%-Intervall reicht von −5,29 bis +10,84 bps und umfasst null. **Keine** Zelle hat ein vollständig positives Netto-Konfidenzintervall.

Damit gibt es derzeit keinen belastbaren Grund für eine session-gesteuerte CMA-Suche oder einen vollständigen T-000184-Lauf. Die positive Zelle ist ein Kandidat für weitere Diagnose, kein Nachweis eines Signals.

## Versuchsaufbau

- Nur EUR/USD; Signalzeitraum 2022-01-03 bis 2022-12-18 UTC. Barrier-Labels dürfen die 96-Stunden-Purge bis 2022-12-22 23:00 UTC nutzen.
- Features: `d1_slope`, `h4_regime`, `cs_diff16`, `cs_imp4`, `h1_pullback`, `h1_donchian`, `h1_clv_imp`.
- Zeitfenster: 00–06, 07–11, 12–16 und 17–20 UTC.
- Barrier-Label: letzte abgeschlossene H4-ATR14; SL 1,25 ATR; TP 2,5 ATR; maximal 96 H1-Bars; Freitagsschluss; bei Kollision in derselben Kerze zählt der Stop zuerst.
- Brutto- und Netto-EV sowie Spearman-IC; Unsicherheitsintervalle für EV wochenweise geclustert. Die überlappenden Labels sind keine Portfolio-PnL-Kurve.
- Kein Dev-OOS-Fold und kein 2025-Holdout-Ergebnis wurde geladen.

## Einschränkungen

1. Die Netto-Kosten verwenden einen **statischen All-day-P90-Spread** von 0,00008, zusätzlich 0,00003 Kommission je Seite und 0,00002 Slippage. Die verfügbaren H1-OHLCV-Daten enthalten keine historische Bid/Ask-Zeitreihe; stündliche Spread-Profile konnten daher nicht geschätzt werden.
2. Die Session-Hypothese wurde durch die zuvor betrachtete T-000183-Sessionauswertung angeregt. Der Screen ist deshalb explorativ und nicht K_eff-neutral.
3. Die festen UTC-Fenster entsprechen wegen Sommerzeit nicht durchgehend denselben lokalen London-/New-York-Zeitfenstern.
4. Einzelne Feature-Richtungen und die Grenzwerte wurden nicht in einem Portfolio-Backtest mit realen Ausführungen validiert.

## Nächster sinnvoller Schritt

Vor einer größeren Suche zuerst historische Bid/Ask- oder Spread-Daten beschaffen und eine einzige Session-Hypothese samt Kostenregel vorab fixieren. Danach wäre eine neue, klar abgegrenzte Validierung sinnvoll; die positive Zelle hier sollte dafür als Hypothese und nicht als bereits unabhängiger Erfolg behandelt werden.

## Dateien

Das ZIP enthält den vollständigen Ergebnisbericht, die CSV-Tabelle, die Studienkonfiguration und den Runner. Geklippten Trainingsinput enthält es nicht.
