from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WalkForwardSplit:
    fold_id: int
    train_start: int
    train_end: int
    val_start: int
    val_end: int
    test_start: int
    test_end: int


@dataclass
class CandidateEvaluation:
    fold_id: int
    seed_index: int
    generation: int
    population_index: int
    train_fitness: float
    validation_fitness: float
    oos_log_ret: float
    oos_max_dd: float
    oos_trades: int
    weights: np.ndarray


@dataclass
class FoldResult:
    split: WalkForwardSplit
    best_val_fitness: float
    learned_deadband: float
    ipop_restarts: int
    single_oos_log_ret: float
    single_oos_max_dd: float
    single_oos_trades: int
    ensemble_oos_log_ret: float
    ensemble_oos_max_dd: float
    ensemble_oos_trades: int
    buy_hold_oos_log_ret: float
    ensemble_step_returns: np.ndarray
    ensemble_weights: np.ndarray
    candidate_evaluations: list[CandidateEvaluation]


@dataclass
class WalkForwardReport:
    folds: list[FoldResult]
    chained_ensemble_returns: np.ndarray
    chained_buy_hold_returns: np.ndarray
    total_ensemble_log_ret: float
    total_ensemble_max_dd: float
    total_ensemble_trades: int
    total_single_log_ret: float
    total_buy_hold_log_ret: float
