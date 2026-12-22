# Gesamthandbuch: Evolutionaere Trading-Bots (Konzept, Mathematik, CMA-ES & Forex-Praxis)

Dieses Dokument fasst alle Erkenntnisse, Design-Entscheidungen, mathematischen Formeln und Praxis-Leitlinien unseres gesamten Entwicklungsprozesses an einem Ort zusammen. Die vertiefenden Einzelkapitel liegen zusaetzlich in `docs/01_*.md` bis `docs/05_*.md`.

---

## 1. Kernidee: Warum Neuroevolution fuer diskrete Strategien?

- **Nicht-Differenzierbarkeit als Vorteil:** Diskrete Zielpositionen (`Short = -1`, `Flat = 0`, `Long = +1`), Hysterese-Totzonen (`deadband`), reale Ordergebuehren, Session-Spreads und der Maximum Drawdown besitzen keine brauchbaren analytischen Ableitungen. Evolutionaere Algorithmen optimieren direkt die echte Netto-Bilanz ganzer Handelsperioden ohne instabile Q-/Value-Schaetzer.
- **Hauptgegner Overfitting:** Bei tausenden getesteten Netzvarianten findet ein ungeschuetzter Evolutions-Loop selbst auf reinem Zufallsrauschen scheinbar profitable Kurven, die im Live-Handel versagen.
- **Die 6 eingebauten Verteidigungslinien:**
  1. Kompaktes Netz (`16 -> 12 -> 3` + Deadband-Gen = **244 Parameter** im Forex-H1-Profil).
  2. Ausschliesslich stationaere, auf `(-1, 1)` normierte Inputs (keine Rohpreise).
  3. Zufaelliges Episoden-Sampling pro Generation + konservative `Median + CVaR_0.5`-Bewertung.
  4. Ausreisser-Kappung (`alpha_out = 0.75` auf den groessten Einzel-Trade gegen „One-Hit-Wonders“).
  5. Ehrliche **`Open[t+1]`-Ausfuehrung** mit volatilitaetsgekoppelter Slippage, Rollover-Spreads und Swaps.
  6. Rollierendes **Multi-Seed-Walk-Forward** mit strikter Purge-Luecke und Mehrheits-Ensemble.

---

## 2. Das 16-Feature-Set (Forex-Konfiguration)

Alle Features werden streng kausal berechnet (Wert an Index `t` nutzt nur Daten `<= t`) und ueber `tanh(z / 2.5)` weich auf `(-1, 1)` begrenzt:

| Index | Kategorie | Feature | Kurzbeschreibung |
|---|---|---|---|
| `x_1..x_4` | Momentum | Vola-normierte Log-Renditen | Zeithorizonte `k in {1, 4, 16, 64}`, normiert durch `sigma_t * sqrt(k)` |
| `x_5` | Struktur | ATR-Trendabstand | `(Close_t - EMA_50) / ATR_14` (Ueberdehnung / Mean-Reversion) |
| `x_6` | Struktur | Normierte EMA-Steigung | `(EMA_20,t - EMA_20,t-5) / ATR_14` (Trendrichtung & -staerke) |
| `x_7` | Volatilitaet | Volatilitaets-Regime | `2 * ln(ATR_14 / ATR_100)` (Kompression vs. Vola-Explosion) |
| `x_8` | Mikrostruktur | Close Location Value | `(2*Close - High - Low) / (High - Low)` direkt in `[-1, 1]` |
| `x_9` | Mikrostruktur | Relative Kerzenspanne | `(High - Low) / ATR_14 - 1` |
| `x_10` | Aktivitaet | Log-Tickvolumen Z-Score | Rollierender 50er Z-Score auf `ln(V + 1)` (stabil `0.0` falls `V = 0`) |
| `x_11` | Aktivitaet | Volumen-Schlusskursdruck | `x_8 * x_10` |
| `x_12, x_13` | FX-Sessions | Zyklische UTC-Stunde | `sin(2*pi*t/86400)` und `cos(2*pi*t/86400)` fuer Tokio/London/NY/Rollover |
| `x_14` | Eigenzustand | Aktuelle Position | `prev_pos` aus `{-1, 0, +1}` |
| `x_15` | Eigenzustand | Normierte Haltedauer | `tanh(hold_bars / 24)` |
| `x_16` | Eigenzustand | Unrealisierter PnL (ATR) | `tanh(prev_pos * (Close_t - Open_fill) / (2 * ATR_14))` |

---

## 3. Optimierung: Warum `sep-CMA-ES` + Hybrid + IPOP?

- Ein einfacher genetischer Algorithmus mit isotropem Rauschen konvergiert bei ~250 korrelierten Netzgewichten oft langsam; Voll-Matrix-CMA-ES lernt wegen `O(1/d^2)`-Lernraten auf ~30.000 Kovarianzeintraegen anfangs zu traege.
- **`sep-CMA-ES` (`diagonal_gens = 30`)** passt die 244 Einzel-Varianzen mit `O(1/d)`-Geschwindigkeit an und uebergibt danach optional an die volle Kovarianzmatrix fuer das Feintuning.
- **IPOP-Restarts (`stagnation_gens = 18`, `ipop_factor = 1.5`)** starten festgefahrene Seeds automatisch mit groesserer Population neu.
- **Co-evolviertes Deadband (`evolve_deadband = true`)** laesst CMA-ES selbst lernen, wie gross der Logit-Vorsprung fuer einen Positionswechsel angesichts der Spreads sein muss.

---

## 4. Forex-Startleitfaden auf einen Blick

1. **Zeitrahmen & Paare:** Starte auf **H1** (oder M30) mit den liquidesten Majors (**`EUR/USD`**, **`USD/JPY`**, **`GBP/USD`**). Auf M1/M5 frisst das Spread-zu-ATR-Verhaeltnis diskrete Signale meist auf.
2. **Zeitzone:** Historische Daten moeglichst durchgehend in **UTC** bereitstellen, damit Session-Features (`x_12, x_13`), Rollover-Spread (`21:00-23:00 UTC`), Swap-Buchung (`22:00 UTC`, mittwochs 3x) und Freitags-Glattstellung (`20:00 UTC`) exakt greifen.
3. **Cross-Pair-Generalisierung:** Nutze `extra_train_paths` in `configs/forex_majors_1h.toml`, um z. B. waehrend des Trainings auf `EUR/USD` gleichzeitig Episoden aus `GBP/USD` einzustreuen.
4. **Export & Live-Shadow-Test:** Mit `--export-dir results/fx_h1` speichert die CLI sowohl `oos_equity_curve.csv` (plotbar via `scripts/plot_oos_equity.py`) als auch `latest_fold_ensemble_weights.npy` fuer einen mehrwoechigen Demo-/Paper-Trading-Abgleich.
