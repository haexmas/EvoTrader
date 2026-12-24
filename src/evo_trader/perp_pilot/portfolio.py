"""Weekly long/short accounting shared by every arm (FR-005, FR-006, P-05 to P-13)."""

from __future__ import annotations

import numpy as np

from evo_trader._numba import njit
from evo_trader.perp_pilot.panel import WeeklyPanel

BASE_COST = 0.0010
STRESS_COST = 0.0020
MIN_CONTRACTS = 40


@njit(cache=True, nogil=True)
def _set_targets(scores, count, target):
    """Write equal-weight quintile targets for one week; ties keep slot order (P-17)."""
    order = np.empty(count, dtype=np.int64)
    for slot in range(count):
        place = slot
        while place > 0 and scores[order[place - 1]] < scores[slot]:
            order[place] = order[place - 1]
            place -= 1
        order[place] = slot
    target[:] = 0.0
    side = count // 5
    for place in range(side):
        target[order[place]] = 0.5 / side
        target[order[count - 1 - place]] = -0.5 / side


@njit(cache=True, nogil=True)
def simulate_weeks(
    scores, n_contracts, symbol_ids, price_return, funding, forced_exit, enterable, n_symbols, cost
):
    """Net return per week, starting and ending in cash."""
    n_weeks = len(n_contracts)
    net = np.zeros(n_weeks)
    drifted = np.zeros(n_symbols)
    target = np.zeros(symbol_ids.shape[1])
    for week in range(n_weeks):
        count = n_contracts[week]
        if count >= MIN_CONTRACTS:
            _set_targets(scores[week], count, target)
            for slot in range(count):
                if not enterable[week, slot]:
                    target[slot] = 0.0
        else:
            target[:] = 0.0

        traded = 0.0
        for slot in range(count):
            symbol = symbol_ids[week, slot]
            traded += abs(target[slot] - drifted[symbol])
            drifted[symbol] = 0.0
        for symbol in range(n_symbols):
            traded += abs(drifted[symbol])
            drifted[symbol] = 0.0

        gross = 0.0
        for slot in range(count):
            weight = target[slot]
            if weight == 0.0:
                continue
            gross += weight * (price_return[week, slot] - funding[week, slot])
            end_weight = weight * (1.0 + price_return[week, slot])
            if forced_exit[week, slot] or week == n_weeks - 1:
                traded += abs(end_weight)
            else:
                drifted[symbol_ids[week, slot]] = end_weight

        net[week] = gross - cost * traded
        if net[week] <= -1.0:
            net[week] = -1.0
            break
        for slot in range(count):
            drifted[symbol_ids[week, slot]] /= 1.0 + net[week]
    return net


def target_weights(panel: WeeklyPanel, scores: np.ndarray) -> np.ndarray:
    """Target weights (week, slot) before contracts without an entry price drop out (P-05)."""
    weights = np.zeros(panel.symbol_ids.shape)
    for week, count in enumerate(panel.n_contracts):
        if count >= MIN_CONTRACTS:
            _set_targets(scores[week], count, weights[week])
    return weights


def net_returns(panel: WeeklyPanel, scores: np.ndarray, cost: float = BASE_COST) -> np.ndarray:
    """Weekly net returns of the quintile portfolio built from ``scores`` (week, slot)."""
    if scores.shape != panel.symbol_ids.shape:
        raise ValueError(f"scores have shape {scores.shape}, expected {panel.symbol_ids.shape}")
    if not np.all(np.isfinite(scores[panel.used])):
        raise ValueError("scores of used slots must be finite")
    return simulate_weeks(
        scores,
        panel.n_contracts,
        panel.symbol_ids,
        panel.price_return,
        panel.funding,
        panel.forced_exit,
        panel.enterable,
        panel.n_symbols,
        cost,
    )
