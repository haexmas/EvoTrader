# 2. Stationaeres 16-Feature-Set & Mathematische Fitness-Funktion

## Warum alle Features in `[-1, 1]` liegen sollten

In evolutionaeren Algorithmen verschieben Mutationen Gewichte anfangs mit vergleichbarer Größenordnung. Haette ein Input Werte um `[-50, 50]` und ein anderer um `[-0.005, 0.005]`, wuerde das Netz faktisch blind fuer das zweite Feature. Deshalb transformieren wir kausale Z-Groessen weich ueber:

$$x_{i,t} = \tanh\left(\frac{z_{i,t}}{2.5}\right) \in (-1, 1)$$

Im Normalbereich ($|z| \le 2$) bleibt die Abbildung nahezu linear; extreme News-Spikes ($|z| > 8$) werden sanft auf $\pm 1$ begrenzt.

## Die 16 Inputs im Ueberblick (Forex-Modus mit `use_time_features = true`)

Alle Markt-Features am Index $t$ verwenden **ausschliesslich Daten $\le t$** (durch `tests/test_causality.py` automatisiert abgesichert):

1. **`x_1..x_4` – Vola-normierte Log-Renditen ($k \in \{1, 4, 16, 64\}$):**
   $z_{k,t} = \frac{\ln(P_t / P_{t-k})}{\sigma_t \sqrt{k} + \epsilon}$ mit exponentiell gewichteter Rendite-Standardabweichung $\sigma_t$. Macht ruhige Asien-Stunden und EZB/FED-Impulse vergleichbar.
2. **`x_5` – ATR-Abstand zum mittelfristigen Trend:**
   $z_{5,t} = \frac{P_t - \text{EMA}_{50}(P)_t}{\text{ATR}_{14,t} + \epsilon}$ (Ueberdehnung / Mean-Reversion-Potenzial).
3. **`x_6` – Normierte Trend-Steigung:**
   $z_{6,t} = \frac{\text{EMA}_{20}(P)_t - \text{EMA}_{20}(P)_{t-5}}{\text{ATR}_{14,t} + \epsilon}$ (Trendstaerke vs. Seitwaertsmarkt).
4. **`x_7` – Volatilitaets-Regime:**
   $z_{7,t} = 2 \ln\left(\frac{\text{ATR}_{14,t} + \epsilon}{\text{ATR}_{100,t} + \epsilon}\right)$ (Volatilitaets-Kompression vor Ausbruechen vs. Erschoepfung).
5. **`x_8` – Close Location Value (CLV):**
   $x_{8,t} = \frac{2 P_t - H_t - L_t}{H_t - L_t + \epsilon} \in [-1, 1]$ (Kerzenschluss nahe Hoch/Tief, Dochte & Ablehnungen).
6. **`x_9` – Relative Kerzenspanne:**
   $z_{9,t} = \frac{H_t - L_t}{\text{ATR}_{14,t} + \epsilon} - 1$.
7. **`x_10` – Rollierender Log-Volumen / Tick-Volumen Z-Score (Fenster 50):**
   Normiert Broker-spezifisches Tick-Volumen lokal. Falls ein Forex-Feed `volume == 0` liefert, faellt $x_{10,t}$ sauber auf `0.0` zurueck.
8. **`x_11` – Volumen-gewichteter Schlusskursdruck:**
   $x_{11,t} = x_{8,t} \cdot x_{10,t}$.
9. **`x_12, x_13` – Zyklische UTC-Tageszeit (`sin_hour_utc`, `cos_hour_utc`):**
   $\sin(2\pi t_{\text{day}} / 86400)$ und $\cos(2\pi t_{\text{day}} / 86400)$. Kodiert Handels-Sessions (Tokio, London, New York, Rollover) stetig ohne Mitternachts-Sprung. *(Optional abschaltbar via `use_time_features = false` -> dann 14 Inputs).*
10. **`x_14` (bzw. `x_12`) – Aktuelle eigene Position:**
    $p_{t-1} \in \{-1, 0, +1\}$ (unerlaesslich, damit das Netz Halten von Neueinstiegen unterscheiden kann).
11. **`x_15` (bzw. `x_13`) – Normierte Haltedauer:**
    $\tanh(\tau_t / 24) \in [0, 1)$.
12. **`x_16` (bzw. `x_14`) – Unrealisierter PnL in ATR-Einheiten:**
    $\tanh\left(\frac{p_{t-1}(P_t - P_{\text{entry}})}{2 \cdot \text{ATR}_{14,t} + \epsilon}\right)$ mit echtem Fill-Preis $P_{\text{entry}} = \text{Open}_{t_{\text{fill}}}$.

---

## Die 4-stufige Fitness-Funktion (`engine/fitness.py`)

### A. Netto-Rendite & Ausreisser-Bereinigung
Nach Abzug aller Spreads, dynamischer Slippage und Overnight-Swaps ergibt sich die kumulierte Log-Equity $R_m$ einer Episode $m$. Vom besten Einzel-Trade $r_{\max, m}^{\text{trade}}$ wird der Anteil $\alpha_{\text{out}}$ (Standard `0.75`) abgezogen:

$$\tilde{R}_m = R_m - \alpha_{\text{out}} \cdot \max\left(0, r_{\max, m}^{\text{trade}}\right)$$

### B. Vorzeichen-sicherer Risiko-Score $Q_m$
Verhindert sowohl die Nenner-Explosion bei Fast-Null-Trades (durch Risiko-Boden $\epsilon_0$) als auch die Vorzeichen-Inversion klassischer Sharpe-/Sortino-Ratios bei negativen Renditen:

$$Q_m = \frac{\max(0, \tilde{R}_m)}{L_{\text{down}, m} + \kappa_{\text{dd}} \cdot \text{MDD}_m + \epsilon_0} + \frac{\min(0, \tilde{R}_m)}{\epsilon_0} - \lambda_{\text{dd}} \cdot \max\left(0, \text{MDD}_m - d_{\text{tol}}\right)^2$$

### C. Glatte Strafterme statt harter „Death Cliffs“
- **Gegen Hyperaktivitaet:** $P_{\text{turn}, m} = \lambda_{\text{l1}} \bar{\tau}_m + \lambda_{\text{turn}} \max(0, \bar{\tau}_m - \tau_{\text{free}})^2$
- **Gegen statistische Inaktivitaet:** $P_{\text{min}, m} = \lambda_{\text{min}} \left(\max\left(0, 1 - \frac{N_m}{N_{\min}}\right)\right)^2$ (liefert ab 0 Trades einen stetigen Gradienten Richtung Mindeststichprobe $N_{\min}$).

### D. Episoden-Aggregation & Gewichts-Regularisierung
Ueber $M$ gezogene Episoden pro Generation:

$$\mathcal{F}(\boldsymbol{\theta}) = 0.5 \cdot \text{Median}(S_{1..M}) + 0.5 \cdot \text{CVaR}_{0.5}(S_{1..M}) - \lambda_w \cdot \frac{1}{d} \sum_{j=1}^d \theta_j^2$$
