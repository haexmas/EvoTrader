"""Known nonlinear signal for the detection check (FR-016, P-36, P-37)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from evo_trader.perp_pilot.arms import rank_weeks, evaluation_returns
from evo_trader.perp_pilot.formula import MUL, Formula, evaluate
from evo_trader.perp_pilot.panel import FEATURE_NAMES, WeeklyPanel, Window
from evo_trader.perp_pilot.portfolio import BASE_COST
from evo_trader.perp_pilot.statistics import sharpe

KNOWN_FORMULA = (MUL, FEATURE_NAMES.index("ret_7d"), FEATURE_NAMES.index("vol_28d"))
TARGET_SHARPE = 3.0
TOLERANCE = 0.01


def known_scores(panel: WeeklyPanel, known: Formula = KNOWN_FORMULA) -> np.ndarray:
    """Rank of the planted formula per week."""
    return rank_weeks(evaluate(known, panel.feature_ranks), panel.n_contracts)


def _lift(panel: WeeklyPanel, known: np.ndarray, strength: float) -> WeeklyPanel:
    lifted = np.maximum(panel.price_return + strength * known, -1.0)
    return replace(panel, price_return=np.where(panel.used, lifted, panel.price_return))


def plant_signal(
    panel: WeeklyPanel, strength: float, known: Formula = KNOWN_FORMULA
) -> WeeklyPanel:
    """Add ``strength`` times the known rank to every week's price return."""
    return _lift(panel, known_scores(panel, known), strength)


def _mean_sharpe(
    panels: Sequence[WeeklyPanel],
    known: Sequence[np.ndarray],
    windows: Sequence[Window],
    strength: float,
) -> float:
    test_weeks = slice(windows[0].test_start, windows[-1].test_stop)
    ratios = [
        sharpe(
            evaluation_returns(
                _lift(panel, scores, strength), windows, scores[test_weeks], BASE_COST
            )
        )
        for panel, scores in zip(panels, known)
    ]
    return float(np.mean(ratios))


def calibrate_strength(
    panels: Sequence[WeeklyPanel], windows: Sequence[Window], known: Formula = KNOWN_FORMULA
) -> float:
    """The common strength at which the known formula averages the target Sharpe ratio."""
    scores = [known_scores(panel, known) for panel in panels]
    low, high = 0.0, 0.001
    while _mean_sharpe(panels, scores, windows, high) < TARGET_SHARPE:
        low, high = high, 2.0 * high
        if high > 1.0:
            raise RuntimeError("the planted signal does not reach the target Sharpe ratio")
    for _ in range(60):
        middle = (low + high) / 2.0
        reached = _mean_sharpe(panels, scores, windows, middle)
        if abs(reached - TARGET_SHARPE) <= TOLERANCE:
            return middle
        low, high = (middle, high) if reached < TARGET_SHARPE else (low, middle)
    raise RuntimeError("calibration of the planted signal did not converge")
