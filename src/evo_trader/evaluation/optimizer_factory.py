from __future__ import annotations

import numpy as np

from evo_trader.config import ExperimentConfig
from evo_trader.optimizers.base import AskTellOptimizer
from evo_trader.optimizers.cma_es import CustomCMAES, PyCMAAdapter
from evo_trader.optimizers.ga import GeneticAlgorithmOptimizer


def _build_optimizer(
    cfg: ExperimentConfig,
    param_scales: np.ndarray,
    seed: int,
    pop_size_override: int | None = None,
) -> AskTellOptimizer:
    rng = np.random.default_rng(seed)
    x0 = rng.normal(0.0, 0.25 * param_scales)
    pop_size = int(pop_size_override if pop_size_override is not None else cfg.optimizer.pop_size)
    kind = cfg.optimizer.kind.lower()

    if kind == "cma_custom":
        return CustomCMAES(
            x0=x0,
            sigma0=cfg.optimizer.sigma0,
            pop_size=pop_size,
            param_scales=param_scales,
            diagonal_gens=cfg.optimizer.diagonal_gens,
            seed=seed,
        )
    if kind == "cma_pycma":
        return PyCMAAdapter(
            x0=x0,
            sigma0=cfg.optimizer.sigma0,
            pop_size=pop_size,
            param_scales=param_scales,
            diagonal_gens=cfg.optimizer.diagonal_gens,
            seed=seed,
        )
    if kind == "ga":
        return GeneticAlgorithmOptimizer(
            param_scales=param_scales,
            pop_size=pop_size,
            n_generations=cfg.optimizer.n_generations,
            seed=seed,
        )
    raise ValueError(f"Unbekannter Optimizer-Typ: {cfg.optimizer.kind}")
