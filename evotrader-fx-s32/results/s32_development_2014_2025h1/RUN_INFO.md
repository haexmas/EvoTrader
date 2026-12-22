# S-0032 Entwicklungslauf

- Forschungs-ID: `S-0032`
- FWBG-Registrierungen: `T-000250` (`RIDGE_TFF_BIS_REF`), `T-000251` (`EVO_CMA_HYSTERESIS`)
- Daten: Dukascopy-G10-H1 sowie BIS WS_CBPOL und CFTC TFF; alle Eingaben am 2025-07-01 exklusiv abgeschnitten.
- OOS-Auswertung: 2014 bis 2025H1, zwölf chronologische Jahres-Folds.
- Projektweite DSR-Multiplikität: `K_project=208` (206 frühere gemessene eindeutige Konfigurationen plus zwei vorregistrierte S-0032-Arme).
- Holdout ab 2025-07-01: nicht geladen und nicht geöffnet.

## Ergebnis

Vorab-Preflight bestanden: Dollar-Nettoexposure exakt null, Bruttoexposure höchstens 1.0, Kostenlos-Identität exakt und der Zukunftsschock änderte keine früheren Feature- oder Stresswerte.

Die Entwicklungsentscheidung bleibt `NO_GO_DO_NOT_OPEN_HOLDOUT`. Der CMA-Arm erzielte +2.34 bps/Woche netto und Sharpe 0.473, verfehlte aber das registrierte Mindest-Sharpe von 0.50. Sein nominaler einseitiger Wochen-t-Test-p-Wert von 0.0544 besteht das Karten-Gate `p <= 0.10`; das 95%-Zweiwochen-Blockbootstrap-Intervall umfasst dennoch null. Die projektweite DSR-Konfidenz beträgt 0.117 und liegt unter der Holdout-Freigabeschwelle `>= 0.95`; sie ist keine p-Wahrscheinlichkeit und kein `<= 0.10`-Gate. Die gepaarte Differenz gegenüber Ridge war -0.03 bps/Woche mit einem Intervall von [-3.09, +3.06]. Die positive Performance unter 1.25x Kosten plus 50 bps/Jahr Carry-Haircut genügte daher nicht für ein Go.

Der Holdout bleibt geschlossen. Es wurde kein Nachoptimieren anhand dieser Ergebnisse vorgenommen.

## Reproduktion

Aus dem S-0032-Projektordner mit den installierten Projekt-Abhängigkeiten und Zugriff auf FWBG:

```bash
FWBG_WORKSPACE=/home/haex/fwbg \
PYTHONPATH=/home/haex/Projekte/fwbg/src:$PWD/src \
uv run --project /home/haex/Projekte/fwbg python scripts/run_s32_study.py \
  --dukascopy-dir /home/haex/fwbg/data/evotrader/dukascopy_fx20y_preholdout \
  --macro-dir /home/haex/fwbg/data/evotrader/fx_s32_macro \
  --output-dir results/s32_development_2014_2025h1 \
  --prior-project-arms 206
```

Die Reproduktion registriert erneut beide Konfigurationen in FWBG; sie ist deshalb kein zweiter identischer Studienlauf und soll nicht gestartet werden, solange kein expliziter Grund im Forschungsregister dokumentiert wurde.
