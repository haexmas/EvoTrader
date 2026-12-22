# S-0033 Gesamtbericht: Kosten, Fragilität und explorative Ablationen

## Forschungsstatus

- S-0033A: abgeschlossen, FWBG `T-000252`.
- S-0033B: abgeschlossen, explorativ; zwölf Varianten in `T-000253` bis `T-000264` registriert.
- S-0033C: abgeschlossen, reine lokale Daten-/Spread-Abdeckung; keine Renditen oder Signale gelesen.
- Holdout ab `2025-07-01`: nicht geladen.
- `K_project`: 208 nach S-0033A; 220 nach den zwölf S-0033B-Varianten.
- S-0033A-C1 bis C4 bleiben generische Stressannahmen, keine Konditionen eines bestimmten Brokers.

## S-0033A: eingefrorene T-000251-Kostenprüfung

C0 reproduziert den S-0032-Wert exakt: `+2.3372 bps/Woche`, Sharpe `0.473`. T-000251-Genome wurden nicht nachtrainiert. Der Ridge-Referenzarm wurde wie in S-0032 foldweise fit gemacht. Alle hier genannten Intervalle sind Zweiwochen-Blockbootstrap-Intervalle und enthalten null.

| Kostenfall | Netto bps/Woche | Sharpe | Positive Folds | 95%-Block-CI |
|---|---:|---:|---:|---:|
| C0 S-0032-Reproduktion | +2.337 | 0.473 | 9/12 | [-0.54, +5.13] |
| C1 modellierte Prime/ECN-Annahmen | +1.709 | 0.346 | 9/12 | [-1.16, +4.50] |
| C2 modellierte Retail-Raw-ECN-Annahmen | +0.906 | 0.183 | 8/12 | [-1.96, +3.70] |
| C3 modellierte Retail-CFD-Annahmen | +0.302 | 0.061 | 7/12 | [-2.55, +3.09] |
| C4 C2 plus verzögerter Fill-Stress | +0.813 | 0.163 | 9/12 | [-2.07, +3.63] |

Die ähnlichen Spotmittel von C2 und C4 zeigen, dass der verzögerte 11-NY-Fill in diesem Replay den Durchschnitt wenig verändert. Das beweist weder allgemeine Unabhängigkeit von Intraday-Mikrostruktur noch Robustheit in einzelnen Eventfenstern; dafür wurde kein gepaarter Differenztest ausgewiesen.

Unter C1 waren alle sieben LOCO-Ausschlüsse im Mittel positiv. Der größte Rückgang trat beim Ausschluss von JPY auf: `+0.598 bps/Woche`, Sharpe `0.150`. Das ist ein Portfolio-Fragilitätshinweis; die spezifische Hedge-Rolle von JPY folgt daraus allein nicht. Die schwächste gruppierte Phase war 2022–2023 (`-0.464 bps/Woche` unter C1).

## S-0033B: explorative Diagnosen

Die Ergebnisse verwenden dieselben bereits betrachteten Entwicklungsdaten. Sie sind Mechanismendiagnosen und kein neuer unabhängiger Erfolgsnachweis. Der projektweite DSR-Wert ist eine Konfidenzgröße; keine Variante erreicht den Holdout-Schwellenwert `0.95`.

### Evolution und Expositionssteuerung unter C1

| Variante | Netto bps/Woche | Sharpe | Positive Folds | MaxDD |
|---|---:|---:|---:|---:|
| Ridge, 100% Exposition (T-000250-Referenz) | +1.547 | 0.220 | 6/12 | 10.15% |
| Ridge, statische 74.9% | +1.162 | 0.221 | 6/12 | 7.65% |
| Ridge, ex-ante Volatilitätsziel | +1.087 | 0.213 | 6/12 | 7.94% |
| Ridge, Dispersion-Gate | +0.807 | 0.142 | 7/12 | 6.80% |
| Ridge, tägliche Ranghysterese | +1.940 | 0.368 | 8/12 | 5.71% |
| CMA-Hysterese T-000251 | +1.709 | 0.346 | 9/12 | 6.53% |

Die tägliche Ridge-Ranghysterese liegt bei Mittelrendite und Sharpe über CMA; CMA hat einen zusätzlichen positiven Fold. Ohne gepaarten Differenztest und unabhängige Daten lässt sich daraus kein belastbarer Sieger ableiten.

### Feature-Leiter unter C1

| Variante | Netto bps/Woche | Sharpe | Positive Folds |
|---|---:|---:|---:|
| F1: 6 Paare, Preis, alpha 25 | -0.374 | -0.051 | 7/12 |
| F2: 6 Paare, Preis, alpha 250 | -1.107 | -0.150 | 5/12 |
| F3: 7 Paare, Preis | +1.113 | 0.153 | 7/12 |
| F4: plus BIS-Zinsniveau | +1.130 | 0.144 | 7/12 |
| F5: plus BIS-Zinsmomentum | +1.327 | 0.172 | 8/12 |
| F6: plus institutioneller TFF-Flow | +1.757 | 0.248 | 8/12 |
| F7: CMA ohne TFF | +1.464 | 0.296 | 7/12 |
| F8: CMA ohne nichtlineare Gates | +1.256 | 0.247 | 8/12 |

Deskriptiv sind der Sprung von sechs auf sieben Währungen und der institutionelle TFF-Flow mit höheren Nettoerträgen verbunden. Die Leiter identifiziert keine kausalen Einzelbeiträge: Modelle, Merkmale und Trainingsmechanismen sind nicht in jedem Vergleich vollständig identisch, und dieselben Entwicklungsdaten wurden bereits ausgewertet.

## S-0033C: Datenbereitschaft neuer FX-Währungen

Für NOK, SEK, MXN, BRL, ZAR, PLN, CZK und SGD liegen im geprüften lokalen FWBG-Datenbestand keine H1-Dateien, BIS-Caches oder TFF-Caches vor. Der Check hat `returns_inspected=false`; er hat keine Kandidatenrenditen berechnet. CFTC-Vermerke zu möglichen CME-TFF-Kontrakten sind Metadatenhinweise, keine verifizierte lokale Abdeckung. Für alle Kandidaten wäre zusätzlich eine reale historische Forward-/Swap-Datenquelle nötig.

## Folge

T-000251 bleibt unverändert. S-0033B liefert Gründe, einfache tägliche Ranghysterese als Diagnosehypothese im Hinterkopf zu behalten, aber keinen Grund, ein Modell anhand dieses Entwicklungszeitraums auszuwählen oder den Holdout zu öffnen. Der nächste brokerbezogene Schritt erfordert zuerst ein festgelegtes Broker-/Kontoprofil und dessen historische Spread-, Kommissions- und Swapdaten.
