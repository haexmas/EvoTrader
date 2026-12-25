# 6. Kostenbewusstes Ranking

`evo_trader.evaluation.cost_aware` handelt viele Maerkte gleichzeitig, aber nur dort, wo die erwartete Rendite die Kosten uebersteigt. Das Modul ergaenzt die evolutionaeren Agents um ein einfaches trainiertes Vergleichsmodell.

## Warum Prozent statt Rang

Eine Rangliste sagt, welcher Markt besser ist, aber nicht, um wie viel. Sie handelt deshalb auch in ruhigen Phasen, in denen der erwartete Gewinn kleiner ist als Spread und Gebuehren. Eine Prognose in Prozent laesst sich direkt mit den Kosten vergleichen.

## Ablauf

1. **Prognose:** `walk_forward_ridge` schaetzt die Rendite je Markt. Jedes Modell sieht nur Ergebnisse, die beim Training schon bekannt waren (`horizon`).
2. **Handelsregel:** `TradingRule.from_costs` leitet die Schwellen aus Handelskosten, Leihgebuehr und Sicherheitsabstand ab.
3. **Gewichte:** `cost_aware_weights` steigt oberhalb der Schwelle ein und erst beim Vorzeichenwechsel wieder aus. Long und Short sind gleich gross. Gibt es wenige Chancen, sinkt der Einsatz.
4. **Abrechnung:** `net_period_returns` rechnet Kosten auf jede Umschichtung, auch auf die durch Kursbewegung verschobenen Gewichte und auf die Schliessung am Ende.

```python
import numpy as np

from evo_trader.evaluation.cost_aware import (
    TradingRule,
    cost_aware_weights,
    net_period_returns,
    shuffle_outcomes,
    walk_forward_ridge,
)

rng = np.random.default_rng(0)
features = rng.normal(0.0, 0.02, (300, 40, 3))              # Periode, Markt, Merkmal
returns = -0.3 * features[:, :, 0] + rng.normal(0.0, 0.02, (300, 40))

def yearly_gain(outcome):
    forecast = walk_forward_ridge(features, outcome, first_test=100, refit_every=52, horizon=1)
    rule = TradingRule.from_costs(0.001, borrow_per_horizon=0.001, margin=0.001, full_size=10)
    weights = cost_aware_weights(forecast[100:], rule)
    return net_period_returns(weights, returns[100:], 0.001, borrow_per_period=0.001).mean() * 52

print(yearly_gain(returns), yearly_gain(shuffle_outcomes(returns, rng)))
```

## Was der Aufrufer sicherstellen muss

- **Zeitbezug:** `returns[t]` beginnt mit der Ausfuehrung *nach* dem Signal `t`, nicht mit dem Signalkurs selbst.
- **Zentrierung:** Merkmale und Zielwerte je Periode um Mittelwert oder Median bereinigen. Das Modell hat keine Konstante.
- **Fehlende Maerkte:** `NaN` in den Merkmalen schliesst einen Markt aus. Fehlt die Rendite einer gehaltenen Position, bricht die Abrechnung ab, statt null anzunehmen.

## Pruefungen vor jedem Vertrauen

- **Gemischte Ziele:** `shuffle_outcomes` vertauscht die Ergebnisse je Periode. Ein sauberes Training darf danach nichts mehr verdienen. Handelt das Modell dann gar nicht, sagt der Test wenig ueber die Hoehe des echten Ergebnisses.
- **Verdoppelte Kosten** und ein um eine Periode verspaeteter Einstieg.
- **Ungesehener Zeitraum:** Regel und Schwellen vorher festlegen und nur einmal ansehen.
