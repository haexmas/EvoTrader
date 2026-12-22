from __future__ import annotations

import numpy as np

from evotrader_fx_s32.cma_hysteresis import (
    GENOME_DIM,
    SepCMAESOptimizer,
    _weekly_sharpe_from_daily,
    cma_training_fitness,
)
from evotrader_fx_s32.panel_builder import Daily10NYPanel
from evotrader_fx_s32.simulator import evaluate_weight_path, generate_seed_weights
from evotrader_fx_s32.walk_forward import S32Fold


def _project_cma_genome_constraints(
    raw: np.ndarray,
    zero_tff_features: bool = False,
    disable_nonlinear_gates: bool = False,
) -> np.ndarray:
    """Erzwingt strukturelle Feature- oder Gate-Abschaltungen fuer kontrollierte CMA-Ablationen."""
    g = raw.copy()
    if zero_tff_features:
        g[4] = 0.0
        g[5] = 0.0
        g[9] = -18.0  # sigmoid(-18) ~ 0 => kappa_crowd = 0
    if disable_nonlinear_gates:
        g[6] = -18.0  # alpha_stress ~ 0
        g[7] = 0.0    # beta_safe = 0
        g[9] = -18.0  # kappa_crowd ~ 0
    return g


def _train_constrained_cma_committee(
    panel: Daily10NYPanel,
    fold: S32Fold,
    fold_idx: int,
    zero_tff_features: bool,
    disable_nonlinear_gates: bool,
    pop_size: int = 40,
    n_generations: int = 24,
    n_seeds: int = 5,
) -> np.ndarray:
    ckpts = {6, 12, 18, n_generations}
    selected = []
    for s_i in range(n_seeds):
        seed = 32000 + fold_idx * 503 + s_i * 97
        opt = SepCMAESOptimizer(dim=GENOME_DIM, pop_size=pop_size, sigma0=0.50, seed=seed)
        best_val = None
        for gen in range(1, n_generations + 1):
            pop = opt.ask()
            fits = np.empty(pop_size, dtype=np.float64)
            for i in range(pop_size):
                p_proj = _project_cma_genome_constraints(
                    pop[i], zero_tff_features=zero_tff_features, disable_nonlinear_gates=disable_nonlinear_gates
                )
                fits[i] = cma_training_fitness(
                    p_proj,
                    panel.features,
                    panel.stress_gate,
                    panel.valid_mask,
                    panel.spot_simple_ret,
                    panel.carry_simple_ret,
                    panel.half_spread_rel,
                    panel.delta_days,
                    fold.train_start,
                    fold.train_end,
                )
            opt.tell(fits)
            if gen in ckpts:
                cand = _project_cma_genome_constraints(
                    opt.mean.copy(),
                    zero_tff_features=zero_tff_features,
                    disable_nonlinear_gates=disable_nonlinear_gates,
                )
                vw = generate_seed_weights(
                    panel.features, panel.stress_gate, panel.valid_mask, cand, fold.val_start, fold.val_end
                )
                vnet, _, _, _, _, _, vexp, _, _ = evaluate_weight_path(
                    vw,
                    panel.spot_simple_ret,
                    panel.carry_simple_ret,
                    panel.half_spread_rel,
                    panel.delta_days,
                    fold.val_start,
                    fold.val_end,
                )
                vsr, _ = _weekly_sharpe_from_daily(vnet, 5)
                act_d = int(np.sum(vexp > 1e-6))
                v_sc = vsr if act_d >= max(10, (fold.val_end - fold.val_start) // 8) else vsr - 4.0
                if best_val is None or v_sc > best_val[0]:
                    best_val = (v_sc, cand)
        assert best_val is not None
        selected.append(best_val[1])
    return np.asarray(selected, dtype=np.float64)
