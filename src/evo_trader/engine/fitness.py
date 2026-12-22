from __future__ import annotations

import math
import numpy as np
from evo_trader._numba import njit


@njit(cache=True)
def compute_episode_fitness(
    equity: float,
    max_trade_pnl: float,
    downside_sq_sum: float,
    max_dd: float,
    total_turnover: float,
    n_trades: int,
    ep_len: int,
    alpha_out: float,
    kappa_dd: float,
    eps0: float,
    d_tol: float,
    lambda_dd: float,
    tau_free: float,
    lambda_l1: float,
    lambda_turn: float,
    n_min: int,
    lambda_min: float,
) -> tuple[float, float, float, float]:
    """
    Berechnet den vierteiligen Anti-Overfitting-Episoden-Score:
    Liefert (total_score, q_score, p_turn, p_min).
    """
    if ep_len <= 0:
        return -100.0, -100.0, 0.0, 0.0

    r_tilde = equity - alpha_out * max(0.0, max_trade_pnl)
    downside_norm = math.sqrt(max(0.0, downside_sq_sum))

    pos_part = max(0.0, r_tilde) / (downside_norm + kappa_dd * max_dd + eps0)
    neg_part = min(0.0, r_tilde) / eps0
    dd_excess = max(0.0, max_dd - d_tol)
    q_score = pos_part + neg_part - lambda_dd * (dd_excess * dd_excess)

    avg_turnover = total_turnover / float(ep_len)
    turn_excess = max(0.0, avg_turnover - tau_free)
    p_turn = lambda_l1 * avg_turnover + lambda_turn * (turn_excess * turn_excess)

    if n_min > 0:
        shortfall = max(0.0, 1.0 - (float(n_trades) / float(n_min)))
        p_min = lambda_min * (shortfall * shortfall)
    else:
        p_min = 0.0

    total_score = q_score - p_turn - p_min
    return total_score, q_score, p_turn, p_min


def aggregate_population_fitness(
    ep_scores: np.ndarray,
    pop_weights: np.ndarray,
    lambda_w: float,
) -> np.ndarray:
    """0.5 * Median + 0.5 * CVaR_0.5 (Durchschnitt der schlechteren Haelfte) - L2-Strafe."""
    sorted_s = np.sort(ep_scores, axis=1)
    half = max(1, sorted_s.shape[1] // 2)
    medians = np.median(sorted_s, axis=1)
    cvar_50 = np.mean(sorted_s[:, :half], axis=1)
    l2_pen = lambda_w * np.mean(pop_weights * pop_weights, axis=1)
    return 0.5 * medians + 0.5 * cvar_50 - l2_pen
