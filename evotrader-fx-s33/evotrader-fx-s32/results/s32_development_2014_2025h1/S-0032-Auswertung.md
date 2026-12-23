# S-0032: G10 FX 10:00-NY Dollar-Neutral Hysteresis

## Entscheidung: `NO_GO_DO_NOT_OPEN_HOLDOUT`

Der zeitlich begrenzte Entwicklungslauf nutzte sieben Nicht-USD/USD-Paare und zwölf chronologische OOS-Folds von 2014 bis 2025H1. Der Zeitraum ab 2025-07-01 wurde nicht geladen. Vorab-Preflight bestanden: maximale absolute USD-Nettoexposition `0.00`, maximale Bruttoexposition `1.00`, Kostenlos-Identität exakt und keine Featureänderung beim Zukunftsschock.

| Arm | Netto bps/Woche | Wochen-Sharpe | Pos. Folds | 95%-2-Wochen-Block-CI | MaxDD | DSR bei K=208 | 1.25x Kosten + 50bps Carry |
|---|---:|---:|---:|---:|---:|---:|---:|
| `RIDGE_TFF_BIS_REF` | +2.37 | 0.338 | 9/12 | [-1.59, +6.35] | 9.16% | 0.050 | +1.32 bps/Woche |
| `EVO_CMA_HYSTERESIS` | +2.34 | 0.473 | 9/12 | [-0.54, +5.13] | 6.17% | 0.117 | +1.56 bps/Woche |

Der CMA-Arm verfehlt das registrierte Sharpe-Ziel `0.50` (erreicht `0.473`). Sein nominaler einseitiger Wochen-t-Test-p-Wert `0.0544` besteht das Karten-Gate `p <= 0.10`; das 95%-Zweiwochen-Blockbootstrap-Intervall enthält dennoch null. Die projektweite DSR-Konfidenz `0.117` liegt weit unter der strengeren Holdout-Freigabeschwelle `0.95` (sie ist keine p-Wahrscheinlichkeit und kein `<=0.10`-Gate). Der gepaarte Unterschied CMA minus Ridge beträgt `-0.03 bps/Woche`, 95%-Block-CI `[-3.09, +3.06]`; ein Vorteil des CMA-Arms ist nicht belegt. Die Stressrendite ist positiv, hebt die Sharpe- und Projekt-DSR-Verfehlungen aber nicht auf.

**Folge:** Kein Aufstieg in den Holdout. Keine Parameter wurden nach Sichtung der Ergebnisse angepasst. FWBG hat beide vorregistrierten Arme als `T-000250` und `T-000251` erfasst.

Die ausführlichen Zahlen stehen in `summary.json` und `folds.csv`; Daten-Cutoff-Audit für BIS/TFF steht separat im FWBG-Datenordner.
