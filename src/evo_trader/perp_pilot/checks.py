"""Technical checks that must hold before real returns are evaluated (FR-017)."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import replace

import numpy as np

from evo_trader.perp_pilot.arms import run_evo
from evo_trader.perp_pilot.daily import DailyBars, build_panel
from evo_trader.perp_pilot.evolution import Found
from evo_trader.perp_pilot.panel import WeeklyPanel, evaluation_windows
from evo_trader.perp_pilot.planted import known_scores
from evo_trader.perp_pilot.portfolio import net_returns, target_weights

_TOLERANCE = 1e-12


def future_is_ignored(bars: DailyBars, panel: WeeklyPanel, week: int) -> bool:
    """Change every bar after the signal time of ``week`` and compare all signals up to it."""
    monday = int((panel.weeks[week] - bars.dates[0]) / np.timedelta64(1, "D"))
    cut = monday - 1  # Sunday's bar closes at the trade time, after the signal (FR-004)
    rng = np.random.default_rng(0)
    close, volume, funding = bars.close.copy(), bars.volume.copy(), bars.funding.copy()
    close[cut:] *= rng.uniform(0.2, 5.0, close[cut:].shape)
    volume[cut:] *= rng.uniform(0.0, 9.0, volume[cut:].shape)
    funding[cut:] += rng.normal(0.0, 0.01, funding[cut:].shape)
    changed = build_panel(
        replace(bars, close=close, volume=volume, funding=funding), panel.weeks[-1]
    )
    last = week + 1
    return (
        np.array_equal(panel.n_contracts[:last], changed.n_contracts[:last])
        and np.array_equal(panel.symbol_ids[:last], changed.symbol_ids[:last])
        and np.array_equal(panel.feature_ranks[:, :last], changed.feature_ranks[:, :last])
        and not np.array_equal(panel.feature_ranks[:, last:], changed.feature_ranks[:, last:])
    )


def weights_are_balanced(panel: WeeklyPanel, scores: np.ndarray) -> bool:
    """Target weights sum to zero after every rebalancing."""
    return bool(np.all(np.abs(target_weights(panel, scores).sum(axis=1)) < _TOLERANCE))


def net_equals_gross_without_cost(panel: WeeklyPanel, scores: np.ndarray) -> bool:
    """At zero cost the net return is price gains plus funding, summed directly (P-09)."""
    outcome = np.where(panel.enterable, panel.price_return - panel.funding, 0.0)
    gross = (target_weights(panel, scores) * outcome).sum(axis=1)
    ruined = np.flatnonzero(gross <= -1.0)
    if len(ruined):
        gross[ruined[0]] = -1.0
        gross[ruined[0] + 1 :] = 0.0
    return bool(np.allclose(net_returns(panel, scores, 0.0), gross, rtol=0.0, atol=_TOLERANCE))


def technical_checks(
    bars: DailyBars,
    panel: WeeklyPanel,
    shuffled: WeeklyPanel,
    mapper: Callable[..., Iterable[Found]],
) -> dict[str, bool]:
    """FR-017, computed on shuffled outcomes only."""
    windows = evaluation_windows(panel.weeks)
    scores = known_scores(shuffled)
    first, second = (run_evo(shuffled, windows, mapper) for _ in range(2))
    return {
        "future_is_ignored": all(
            future_is_ignored(bars, panel, window.test_start) for window in windows
        ),
        "net_equals_gross_without_cost": net_equals_gross_without_cost(shuffled, scores),
        "weights_are_balanced": weights_are_balanced(shuffled, scores),
        "repeat_is_identical": first[1] == second[1] and np.array_equal(first[0], second[0]),
    }
