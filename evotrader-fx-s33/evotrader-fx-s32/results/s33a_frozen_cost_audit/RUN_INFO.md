# S-0033A Ergebnisse

- FWBG-Studie: `S-0033`, Run `T-000252`
- Eingefrorene Strategie: `T-000251`; Genome-SHA256 `4716bbf2ddfc0d1c08aceeb2f7bd4981ce3cc9dbfb35b78d85d533abfac44496`
- Datencutoff: exklusiv `2025-07-01`; Holdout nicht geladen
- `K_project`: 208 vor und nach S-0033A
- T-000251-Genome nachtrainiert: 0
- Ridge-Vergleich: nach dem bestehenden T-000250-Protokoll je Fold refit
- C1-C4: generische Stressannahmen, kein Zielbroker festgelegt
- T+2/T+1-Rollover: Wochentags-Näherung ohne Währungsfeiertage

## Hauptergebnis

C0 reproduziert S-0032 exakt: `+2.3372 bps/Woche`, Sharpe `0.473`. Unter den generischen C1-Annahmen fällt das auf `+1.7090 bps/Woche`, Sharpe `0.346`; C2 ergibt `+0.9058 bps/Woche`, Sharpe `0.183`; C3 ergibt `+0.3020 bps/Woche`, Sharpe `0.061`. Alle diese Blockbootstrap-Intervalle umfassen null. Das sind Sensitivitätsrechnungen, keine Aussage, dass ein bestimmter Broker diese Kosten berechnet.

LOCO bleibt unter C1 in allen sieben Ausschlüssen im Mittel positiv. Der größte Rückgang folgt beim Ausschluss von JPY (`+0.598 bps/Woche`, Sharpe `0.150`). Die Regimezerlegung zeigt die schwächsten Ergebnisse 2022–2023 (`-0.464 bps/Woche` unter C1); 2017–2019 und 2020–2021 sind klar stärker.

Der rechnerische Break-even unter C1 liegt bei insgesamt rund `268 bps/Jahr` modelliertem Swap-Spread je Paar oder `4.47x` der angesetzten C1-Ausführungskosten. Diese Grenze gilt nur innerhalb der festgelegten Modellannahmen.
