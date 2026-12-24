"""The four arms, learned per training window and scored on the test weeks (FR-008)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from evo_trader.perp_pilot.daily import cross_section_rank
from evo_trader.perp_pilot.evolution import (
    N_BLOCKS,
    PILOT_SEARCH,
    START_VALUES,
    Found,
    SearchSettings,
    block_bounds,
    search,
)
from evo_trader.perp_pilot.formula import Formula, evaluate
from evo_trader.perp_pilot.panel import FEATURE_NAMES, WeeklyPanel, Window
from evo_trader.perp_pilot.portfolio import net_returns
from evo_trader.perp_pilot.statistics import sharpe

RIDGE_PENALTIES = (1.0, 10.0, 100.0, 1_000.0, 10_000.0)
_FUNDING_7D = FEATURE_NAMES.index("funding_7d")


@dataclass(frozen=True)
class SearchTask:
    """One independent evolution, so that searches can run in separate processes."""

    train: WeeklyPanel
    window_number: int
    start_value: int
    settings: SearchSettings = PILOT_SEARCH


def run_search(task: SearchTask) -> Found:
    """Module-level entry point for process pools."""
    return search(task.train, task.window_number, task.start_value, task.settings)


def rank_weeks(values: np.ndarray, n_contracts: np.ndarray) -> np.ndarray:
    """Rank each week's contracts to -1..1; unused slots stay 0."""
    ranks = np.zeros_like(values)
    for week, count in enumerate(n_contracts):
        ranks[week, :count] = cross_section_rank(values[week, :count])
    return ranks


def ensemble_scores(formulas: Sequence[Formula], panel: WeeklyPanel) -> np.ndarray:
    """Mean rank of the formulas, the score of ``EVO`` (FR-010)."""
    ranks = [
        rank_weeks(evaluate(formula, panel.feature_ranks), panel.n_contracts)
        for formula in formulas
    ]
    return np.mean(ranks, axis=0)


def _market_adjusted(panel: WeeklyPanel) -> tuple[np.ndarray, np.ndarray]:
    """Return after funding minus the week's universe mean, and the mask of valid slots (P-26)."""
    valid = panel.used & panel.enterable
    outcome = np.where(valid, panel.price_return - panel.funding, 0.0)
    mean = outcome.sum(axis=1) / np.maximum(valid.sum(axis=1), 1)
    return outcome - mean[:, None], valid


def _fit_ridge(panel: WeeklyPanel, weeks: np.ndarray, penalties: Iterable[float]) -> np.ndarray:
    """Ridge coefficients (penalty, feature) learned on the selected weeks (P-27)."""
    target, valid = _market_adjusted(panel)
    valid = valid & weeks[:, None]
    inputs = panel.feature_ranks[:, valid].T
    gram, moment = inputs.T @ inputs, inputs.T @ target[valid]
    identity = np.eye(len(FEATURE_NAMES))
    return np.stack([np.linalg.solve(gram + alpha * identity, moment) for alpha in penalties])


def _linear_scores(weights: np.ndarray, panel: WeeklyPanel) -> np.ndarray:
    return np.tensordot(weights, panel.feature_ranks, axes=1)


def choose_ridge_penalty(train: WeeklyPanel) -> float:
    """Leave one block out, drop the weeks next to it, score by net Sharpe (P-28)."""
    bounds = block_bounds(len(train.weeks))
    ratios = np.empty((len(RIDGE_PENALTIES), N_BLOCKS))
    for block in range(N_BLOCKS):
        start, stop = bounds[block], bounds[block + 1]
        learn = np.ones(len(train.weeks), dtype=bool)
        learn[max(0, start - 1) : stop + 1] = False
        held_out = train.slice(start, stop)
        for index, weights in enumerate(_fit_ridge(train, learn, RIDGE_PENALTIES)):
            ratios[index, block] = sharpe(net_returns(held_out, _linear_scores(weights, held_out)))
    quality = np.nan_to_num(ratios.mean(axis=1) - 0.5 * ratios.std(axis=1, ddof=1), nan=-np.inf)
    best = max(range(len(RIDGE_PENALTIES)), key=lambda i: (quality[i], RIDGE_PENALTIES[i]))
    return RIDGE_PENALTIES[best]


def learn_ridge(train: WeeklyPanel) -> np.ndarray:
    """Feature weights of ``RIDGE``."""
    everything = np.ones(len(train.weeks), dtype=bool)
    return _fit_ridge(train, everything, [choose_ridge_penalty(train)])[0]


def learn_equal(train: WeeklyPanel) -> np.ndarray:
    """Feature weights of ``EQUAL``: signs of the mean weekly rank correlation (P-29)."""
    target, valid = _market_adjusted(train)
    total = np.zeros(len(FEATURE_NAMES))
    for week in range(len(train.weeks)):
        slots = valid[week]
        if slots.sum() < 2:
            continue
        outcome = cross_section_rank(target[week, slots])
        for index in range(len(FEATURE_NAMES)):
            feature = cross_section_rank(train.feature_ranks[index, week, slots])
            if feature.std() > 0 and outcome.std() > 0:
                total[index] += np.corrcoef(feature, outcome)[0, 1]
    return np.where(total < 0, -1.0, 1.0) / len(FEATURE_NAMES)


def _test_panel(panel: WeeklyPanel, windows: Sequence[Window]) -> WeeklyPanel:
    return panel.slice(windows[0].test_start, windows[-1].test_stop)


def linear_arm_scores(
    learn: Callable[[WeeklyPanel], np.ndarray], panel: WeeklyPanel, windows: Sequence[Window]
) -> np.ndarray:
    """Scores over the joined test weeks of an arm that learns feature weights per window."""
    return np.concatenate(
        [
            _linear_scores(
                learn(panel.slice(0, window.train_stop)),
                panel.slice(window.test_start, window.test_stop),
            )
            for window in windows
        ]
    )


def simple_arm_scores(panel: WeeklyPanel, windows: Sequence[Window]) -> dict[str, np.ndarray]:
    """Scores of ``RIDGE``, ``EQUAL`` and ``FUNDING`` over the joined test weeks."""
    return {
        "RIDGE": linear_arm_scores(learn_ridge, panel, windows),
        "EQUAL": linear_arm_scores(learn_equal, panel, windows),
        "FUNDING": -_test_panel(panel, windows).feature_ranks[_FUNDING_7D],
    }


def search_tasks(
    panel: WeeklyPanel, windows: Sequence[Window], settings: SearchSettings = PILOT_SEARCH
) -> list[SearchTask]:
    """The 35 evolutions of one full run, ordered by window and start value."""
    return [
        SearchTask(panel.slice(0, window.train_stop), number, start_value, settings)
        for number, window in enumerate(windows, start=1)
        for start_value in START_VALUES
    ]


def evo_scores(
    panel: WeeklyPanel, windows: Sequence[Window], found: Sequence[Found]
) -> np.ndarray:
    """Scores of ``EVO`` from the results of :func:`search_tasks`, in the same order."""
    size = len(START_VALUES)
    if len(found) != size * len(windows):
        raise ValueError(f"expected {size * len(windows)} search results, got {len(found)}")
    return np.concatenate(
        [
            ensemble_scores(
                [result.formula for result in found[size * index : size * (index + 1)]],
                panel.slice(window.test_start, window.test_stop),
            )
            for index, window in enumerate(windows)
        ]
    )


def run_evo(
    panel: WeeklyPanel,
    windows: Sequence[Window],
    mapper: Callable[..., Iterable[Found]] = map,
    settings: SearchSettings = PILOT_SEARCH,
) -> tuple[np.ndarray, list[Found]]:
    """Scores of ``EVO`` over the joined test weeks; ``mapper`` may be a pool's ``map``."""
    found = list(mapper(run_search, search_tasks(panel, windows, settings)))
    return evo_scores(panel, windows, found), found


def evaluation_returns(
    panel: WeeklyPanel, windows: Sequence[Window], scores: np.ndarray, cost: float
) -> np.ndarray:
    """Net returns over the joined test weeks as one continuous portfolio (P-11)."""
    return net_returns(_test_panel(panel, windows), scores, cost)
