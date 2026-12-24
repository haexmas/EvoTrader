"""Known nonlinear signal for the detection check (FR-016, P-36, P-37)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from evo_trader.perp_pilot.arms import rank_weeks, evaluation_returns
from evo_trader.perp_pilot.formula import MUL, evaluate
from evo_trader.perp_pilot.panel import FEATURE_NAMES, WeeklyPanel, Window
from evo_trader.perp_pilot.portfolio import BASE_COST
from evo_trader.perp_pilot.statistics import sharpe

KNOWN_FORMULA = (MUL, FEATURE_NAMES.index("ret_7d"), FEATURE_NAMES.index("vol_28d"))
TARGET_SHARPE = 3.0
TOLERANCE = 0.01


def known_scores(panel: WeeklyPanel) -> np.ndarray:
    """Rank of the planted product per week."""
    return rank_weeks(evaluate(KNOWN_FORMULA, panel.feature_ranks), panel.n_contracts)


def plant_signal(panel: WeeklyPanel, strength: float) -> WeeklyPanel:
    """Add ``strength`` times the known rank to every week's price return."""
    lifted = np.maximum(panel.price_return + strength * known_scores(panel), -1.0)
    return replace(panel, price_return=np.where(panel.used, lifted, panel.price_return))


def _mean_sharpe(
    panels: Sequence[WeeklyPanel], windows: Sequence[Window], strength: float
) -> float:
    ratios = []
    for panel in panels:
        scores = known_scores(panel)[windows[0].test_start : windows[-1].test_stop]
        planted = plant_signal(panel, strength)
        ratios.append(sharpe(evaluation_returns(planted, windows, scores, BASE_COST)))
    return float(np.mean(ratios))


def calibrate_strength(panels: Sequence[WeeklyPanel], windows: Sequence[Window]) -> float:
    """The common strength at which the known formula averages the target Sharpe ratio."""
    low, high = 0.0, 0.001
    while _mean_sharpe(panels, windows, high) < TARGET_SHARPE:
        low, high = high, 2.0 * high
        if high > 1.0:
            raise RuntimeError("the planted signal does not reach the target Sharpe ratio")
    for _ in range(60):
        middle = (low + high) / 2.0
        reached = _mean_sharpe(panels, windows, middle)
        if abs(reached - TARGET_SHARPE) <= TOLERANCE:
            return middle
        low, high = (middle, high) if reached < TARGET_SHARPE else (low, middle)
    raise RuntimeError("calibration of the planted signal did not converge")
