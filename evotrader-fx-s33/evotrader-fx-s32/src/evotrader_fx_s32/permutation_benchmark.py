from __future__ import annotations

import numpy as np

from evotrader_fx_s32.panel_builder import Daily10NYPanel
from evotrader_fx_s32.simulator import evaluate_weight_path


def paired_random_permutation_benchmark(
    panel: Daily10NYPanel,
    arm_weights: np.ndarray,
    start: int,
    end: int,
    commission_per_side: float = 0.00003,
    n_runs: int = 32,
    seed: int = 202632,
) -> np.ndarray:
    """
    Gepaarter Zufalls-Querschnitts-Benchmark:
    Permutiert fuer jeden Lauf die Waehrungs-Zuordnung des Gewichtsvektors (haelt also exakt denselben
    Brutto-Investitionsgrad, dieselbe `Flat`-Quote und dieselbe Halte-Persistenz wie der getestete Arm,
    aber ohne echte Waehrungs-Selektionsinformation). Gibt die mittlere Netto-Tagesrendite ueber `n_runs` zurueck.
    """
    rng = np.random.default_rng(seed + start)
    n_ccy = arm_weights.shape[1]
    acc = np.zeros(end - start, dtype=np.float64)

    for _ in range(n_runs):
        perm = rng.permutation(n_ccy)
        w_perm = np.where(panel.valid_mask[start:end], arm_weights[:, perm], 0.0)
        # Re-zentriere auf Dollar-Neutralitaet falls einzelne Tage unvollstaendige Maske hatten
        row_sum = w_perm.sum(axis=1, keepdims=True)
        act_cnt = np.maximum(1, (np.abs(w_perm) > 1e-9).sum(axis=1, keepdims=True))
        w_perm = np.where(np.abs(w_perm) > 1e-9, w_perm - row_sum / act_cnt, 0.0)

        nr, _, _, _, _, _, _, _, _ = evaluate_weight_path(
            w_perm,
            panel.spot_simple_ret,
            panel.carry_simple_ret,
            panel.half_spread_rel,
            panel.delta_days,
            start,
            end,
            commission_per_side=commission_per_side,
        )
        acc += nr / float(n_runs)
    return acc
