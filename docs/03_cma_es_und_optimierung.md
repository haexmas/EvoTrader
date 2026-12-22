# 3. Optimierung mit `sep-CMA-ES`, Hybrid-Kovarianz & IPOP-Restarts

## Warum `sep-CMA-ES` bei ~250 bis 300 Netzgewichten schneller konvergiert

Eine volle Kovarianzmatrix $\mathbf{C} \in \mathbb{R}^{d \times d}$ hat bei $d = 244$ Gewichten rund **29.890 freie Eintraege**. Im klassischen Voll-Matrix-CMA-ES skalieren die Lernraten $c_1$ und $c_\mu$ mit $\mathcal{O}(1/d^2)$, was bei wenigen Dutzend verrauschten Trading-Generationen kaum ausreicht, um das Such-Ellipsoid zu formen.

**Separable CMA-ES (`sep-CMA-ES`, `diagonal_gens > 0` oder `-1`)** beschraenkt $\mathbf{C}$ auf die $d$ Diagonalelemente:
- Die Lernrate steigt um den Faktor $\frac{d + 2}{3}$ von $\mathcal{O}(1/d^2)$ auf $\mathcal{O}(1/d)$.
- Der Update-Aufwand sinkt auf $\mathcal{O}(d)$ (keine Eigenwertzerlegung noetig).
- Im **Hybrid-Modus** (z. B. `diagonal_gens = 30` von `45` Generationen) lernt der Optimierer in den ersten 30 Runden rasch die Empfindlichkeit jedes einzelnen Gewichts (inklusive des evolvierbaren Hysterese-Gens) und schaltet fuer die letzten 15 Runden auf die volle Matrix um, um korrelierte Gewichtspaare zwischen Hidden- und Output-Layer gemeinsam zu drehen.

## Vier wichtige Implementierungsdetails in `evo_trader`

1. **Xavier-Startskalierung (`build_mlp_param_scales`):** Input-Gewichte (`1/sqrt(n_in)`), Hidden-Gewichte (`1/sqrt(n_hid)`), Biases (`0.08`) und das optionale Deadband-Gen (`0.35`) besitzen eigene Start-Standardabweichungen, damit `tanh`-Neuronen nicht sofort saettigen.
2. **Verteilungs-Schwerpunkt (`optimizer.center` / `mean`) statt Zufalls-Sample:** Auf verrauschten Episoden ist der gewichtete Schwerpunkt $\mathbf{m}$ der CMA-ES-Verteilung deutlich stabiler als das beste Einzel-Individuum einer Generation.
3. **IPOP-Restarts bei Stagnation (`stagnation_gens` & `ipop_factor`):** Verbessert ein Seed seinen besten Trainingswert ueber `stagnation_gens` Runden nicht mehr, startet eine neue CMA-ES-Instanz an einem frischen Zufallspunkt mit vergroesserter Population (`pop_size * ipop_factor`), waehrend die bisherigen Checkpoints im Kandidaten-Pool fuer die Validierung erhalten bleiben.
4. **Multi-Seed-Mehrheits-Ensemble (`evaluation/ensemble.py`):** Pro Walk-Forward-Fold laufen `n_seeds` komplett unabhaengige Optimierungen. Auf dem abgetrennten Validierungsfenster (`val_bars`) werden die besten Checkpoints ausgewaehlt, die paarweise mindestens `min_ensemble_dist` RMS-Gewichtsabstand einhalten. Gehandelt wird Out-of-Sample nur bei klarer Mehrheit.
