# 1. Konzept: Warum Neuroevolution fuer diskrete Trading-Strategien Sinn ergibt

## Mathematischer Kernvorteil

Diskrete Handelsentscheidungen (`Short = -1`, `Flat = 0`, `Long = +1`), Transaktionskosten bei Positionswechseln (`|p_t - p_{t-1}|`), Hysterese-Schwellen sowie Pfad-Kennzahlen wie der **Maximum Drawdown** sind mathematisch **nicht differenzierbar**.

- **Klassisches Supervised Deep Learning** optimiert meist Vorhersagefehler (z. B. MSE oder Cross-Entropy auf die naechste Kerze), ignoriert dabei aber Pfadabhaengigkeit, Haltedauer und Gebuehren. Ein Modell mit 53 % Trefferquote auf 1-Schritt-Richtungen verliert real oft Geld, weil es staendig das Vorzeichen wechselt.
- **Reinforcement Learning (DQN, PPO)** schaetzt Zwischenwerte ueber Value-/Q-Funktionen, die auf Finanzzeitreihen mit extrem niedrigem Signal-zu-Rausch-Verhaeltnis haeufig instabil divergieren.
- **Neuroevolution / Evolution Strategies (CMA-ES, GA)** behandeln die gesamte Simulation inklusive Gebuehren, Slippage, Swaps und Risiko-Metriken als Blackbox und optimieren direkt das risikoadjustierte Gesamtergebnis kompletter Handelsperioden.

## Das zentrale Risiko: Overfitting (Survivorship Bias in der Evolution)

Finanzmaerkte sind nicht-stationaer und stark verrauscht. Wenn 100 Bots ueber 50 Generationen auf demselben historischen Kursabschnitt gegeneinander antreten, werden **5.000 Strategien** getestet. Selbst auf reinem Zufallsrauschen findet die Selektion dabei fast zwangslaeufig ein Netz, das vergangene Kursspitzen scheinbar perfekt trifft („Auswendiglernen“).

### Unsere 6 Schutzschichten gegen Overfitting

1. **Kleine Netz-Topologie:** Ein kompaktes MLP (`16 -> 12 -> 3` mit ~243 Gewichten fuer Forex) statt tiefer Netze mit zehntausenden Parametern.
2. **Streng stationaere, skalierte Inputs in `(-1, 1)`:** Keine absoluten Preise (ein Bot darf nicht lernen „kaufe EUR/USD bei 1.0823“), sondern ausschliesslich volatilitaets- und volumen-normierte Groessen.
3. **Zufaelliges Episoden-Sampling pro Generation + `CVaR_0.5`-Aggregation:** Jede Generation handelt auf neu gezogenen Teilfenstern; bewertet wird der Schnitt aus Median und der **schlechteren Haelfte aller Episoden**, sodass Spezialisten fuer eine einzelne Marktphase aussortiert werden.
4. **Ausreisser-Kappung (`alpha_out = 0.75`):** Zieht 75 % des besten Einzel-Trades vom Episodenergebnis ab, um „One-Hit-Wonder“-Glucksritter zu bestrafen.
5. **Realistische `Open[t+1]`-Execution mit dynamischer Slippage & Session-Spreads:** Kein Handel zum bereits abgelaufenen Signal-Close `Close[t]`.
6. **Rollierendes Multi-Seed-Walk-Forward mit Purge-Gap:** Strikte zeitliche Trennung in `Training -> Purge -> Anker-Validierung -> Purge -> Out-of-Sample-Test`, gebuendelt als Mehrheits-Ensemble aus unabhaengigen Random-Seeds.

## Architektur-Vergleich (Richtwerte aus der Praxis)

| Ansatz | Evolvierte Parameter | Typische Groesse | Staerken & Schwaechen |
|---|---|---|---|
| **Regel-GA** | Indikator-Schwellen, Stop-Multiplikatoren, Session-Filter | 5 bis 25 | Schnell, leicht interpretierbar, geringere Overfitting-Neigung, begrenzte Ausdruckskraft |
| **Kompaktes MLP + `sep-CMA-ES`** *(in diesem Paket)* | Gewichte eines kleinen Netzes + optionales Hysterese-Gen | 150 bis 350 | Lernt nichtlineare Kombinationen aus Momentum, Volatilitaet, Tageszeit und Eigenposition |
| **NEAT (Topologie-Evolution)** | Gewichte und Verbindungsstruktur wachsen dynamisch | Startet < 40 | Baut Komplexitaet schrittweise auf, schwieriger in schnelle Numba-Vektorisierung zu giessen |
