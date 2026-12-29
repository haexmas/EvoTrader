# OANDA Quiet-Phase Cross-Pair-Replikation

Stand: 29.12.2026

## Ergebnis

Die getestete Definition von Ruhephasen liefert in dieser Stichprobe keinen Hinweis auf eine höhere Rate starker Folgebewegungen. Im zeitlich gehaltenen Test 2025–2026 wurden 43.167 Ruhephasen mit gleich vielen Nicht-Ruhephasen verglichen. Eine starke Bewegung (erste obere oder untere Barriere, oder beide innerhalb derselben Kerze) trat nach 11,4 % der Ruhephasen und nach 19,3 % der gematchten Kontrollen auf. Die Differenz beträgt −7,9 Prozentpunkte.

Der über andere Paare trainierte EvoTrader-Richtungsansatz erzielte über 51 auswertbare Kombinationen aus Testpaar, Zeitrahmen und Ereignislänge durchschnittlich −1,15 Basispunkte je Ereignis. Die beste einzelne Eingangsgröße erzielte +0,42 Basispunkte; eine stets Long-Position erzielte +1,34 Basispunkte. Unter verdoppeltem Spread lag der EvoTrader-Mittelwert bei −1,27 Basispunkten je Ereignis. Das Ergebnis ist nicht stabil über die vier Testpaare.

## Versuchsaufbau

- Daten: OANDA über MT5, EURUSD, GBPUSD, AUDUSD, USDCAD und NZDUSD; M15, H1, H4 und D1 von 2010 bis 2026.
- Ruhephase: bisherige Pilotdefinition mit Kompressionsverhältnis höchstens 0,50 und einem Ereignisbeginn je zusammenhängender Ruhephase.
- Ereignislängen: 3, 6, 12, 24 und 48 Kerzen. Die Bewegungsbarriere lag bei 1,5 × Basis-True-Range × √(2L).
- Kontrollvergleich: Ruheereignisse gegen Nicht-Ruheereignisse, gematcht nach Paar, Zeitrahmen, L, Kalenderjahr und Quintil der Basis-True-Range.
- EvoTrader-Folds: GBPUSD, AUDUSD, USDCAD und NZDUSD jeweils als gehaltenes Testpaar. Training auf den übrigen vier Paaren in 2010–2018, Validierung in 2019–2024, Test auf dem gehaltenen Paar in 2025–2026. EURUSD war kein Testpaar.
- Es gab 51 auswertbare und 29 wegen zu geringer Stichprobe nicht auswertbare Testgruppen.

## Kontrollraten nach Paar

| Paar | Ruhephase | Gematchte Kontrolle | Differenz |
|---|---:|---:|---:|
| AUDUSD | 11,8 % | 18,8 % | −7,0 Prozentpunkte |
| GBPUSD | 12,2 % | 21,2 % | −8,9 Prozentpunkte |
| NZDUSD | 10,8 % | 17,0 % | −6,2 Prozentpunkte |
| USDCAD | 11,1 % | 20,5 % | −9,5 Prozentpunkte |

## Grenzen und Datenkorrektur

Die Kontrollraten sind deskriptiv; überlappende Ereignisfenster bedeuten, dass der Vergleich keine Signifikanzprüfung darstellt. Die Daten stammen von einem Broker und fünf verwandten Währungspaaren; der finale Test deckt nur zwei Jahre ab. Spread ist berücksichtigt, zusätzliche Slippage und Kommission nicht. Der Auswertungscode dieser Replikation ist nicht im Repository versioniert, die Zahlen lassen sich daher aus dem Repository allein nicht nachrechnen. USDJPY wurde wegen erheblicher Datenlücken 2014–2017 ausgeschlossen; USDCHF wegen fehlender vollständiger gemeinsamer Historie.

Bei der ersten Auswertung der kostenbereinigten PnL wurden Pandas-Zeitstempel fälschlich als Nanosekunden interpretiert, obwohl sie in dieser Umgebung Mikrosekunden lieferten. Dadurch waren Ereignisse und OHLC-Kerzen falsch verknüpft. Alle zuvor gemeldeten kostenbereinigten PnL-Zahlen sind ungültig und werden durch die oben genannten korrigierten Werte ersetzt. Der Ereigniskatalog selbst und die zuvor berechneten Richtungs-AUC-Werte waren davon nicht betroffen.

## Schlussfolgerung

Diese Auswertung unterstützt weder eine erhöhte Ausbruchsrate nach den getesteten Ruhephasen noch einen robusten Vorteil der EvoTrader-Richtungsformel. Sie ist ein negatives Forschungsergebnis für diese konkrete Ereignisdefinition und diesen Testaufbau; andere Definitionen oder Märkte wurden damit nicht widerlegt.
