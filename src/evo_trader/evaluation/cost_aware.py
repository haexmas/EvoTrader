"""Cross-sectional trading that acts only when the forecast gain exceeds its cost.

A ridge regression forecasts returns in natural units, not ranks, so a forecast can be compared with a cost. All arrays
are (period, asset); ``NaN`` in a forecast or feature means the asset cannot be held in that period.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TradingRule:
    """Enter above ``enter_long`` or below ``-enter_short``; leave when the forecast changes sign."""

    enter_long: float
    enter_short: float
    full_size: int

    def __post_init__(self) -> None:
        if not (self.enter_long >= 0.0 and self.enter_short >= 0.0):
            raise ValueError("entry thresholds must not be negative")
        if self.full_size < 1:
            raise ValueError("full_size must be at least 1")

    @classmethod
    def from_costs(
        cls, cost_per_side: float, borrow_per_horizon: float, margin: float, full_size: int
    ) -> TradingRule:
        """Round trip plus a safety margin; shorts also earn back the borrow fee of one forecast horizon."""
        if not min(cost_per_side, borrow_per_horizon, margin) >= 0.0:
            raise ValueError("costs and margin must not be negative")
        long = 2.0 * cost_per_side + margin
        return cls(long, long + borrow_per_horizon, full_size)


def walk_forward_ridge(
    features: np.ndarray,
    outcome: np.ndarray,
    *,
    first_test: int,
    refit_every: int,
    horizon: int,
    penalty: float = 100.0,
) -> np.ndarray:
    """Forecasts from ``first_test`` on, each made by a model that saw only outcomes already known when it was fitted.

    ``features`` is (period, asset, feature) and should be centred per period, since the model has no intercept.
    ``outcome[t]`` must be known at period ``t + horizon``; a model fitted at period ``s`` learns from
    ``t <= s - horizon``.
    """
    if features.ndim != 3 or outcome.shape != features.shape[:2]:
        raise ValueError(f"features {features.shape} do not match outcome {outcome.shape}")
    if horizon < 1 or refit_every < 1 or penalty <= 0.0:
        raise ValueError("horizon and refit_every must be at least 1, penalty must be positive")
    if not horizon <= first_test < len(outcome):
        raise ValueError("first_test must leave at least one known outcome and one test period")

    present = np.isfinite(features).all(axis=2)
    forecast = np.full(outcome.shape, np.nan)
    for start in range(first_test, len(outcome), refit_every):
        known = slice(0, start - horizon + 1)
        rows = present[known] & np.isfinite(outcome[known])
        inputs, target = features[known][rows], outcome[known][rows]
        if len(target) <= features.shape[2]:
            raise ValueError(f"only {len(target)} training rows before period {start}")
        scale = inputs.std(axis=0)
        # A constant feature gets no weight; its computed deviation can be a rounding error above zero.
        scale[scale <= 1e-12 * np.abs(inputs).max(axis=0)] = np.inf
        inputs = inputs / scale
        gram = inputs.T @ inputs + penalty * np.eye(inputs.shape[1])
        weights = np.linalg.solve(gram, inputs.T @ target) / scale
        test = slice(start, start + refit_every)
        forecast[test] = np.where(present[test], np.nan_to_num(features[test]) @ weights, np.nan)
    return forecast


def cost_aware_weights(forecast: np.ndarray, rule: TradingRule) -> np.ndarray:
    """Balanced target weights: equal long and short exposure that shrinks when few forecasts exceed their cost."""
    weights = np.zeros(forecast.shape)
    long = np.zeros(forecast.shape[1], dtype=bool)
    short = long.copy()
    for period, row in enumerate(np.nan_to_num(forecast)):
        long = (row > rule.enter_long) | (long & (row > 0.0))
        short = (row < -rule.enter_short) | (short & (row < 0.0))
        exposure = min(long.sum(), short.sum(), rule.full_size) / rule.full_size
        if exposure > 0.0:
            weights[period, long] = exposure / long.sum()
            weights[period, short] = -exposure / short.sum()
    return weights


def net_period_returns(
    weights: np.ndarray, returns: np.ndarray, cost_per_side: float, borrow_per_period: float = 0.0
) -> np.ndarray:
    """Net gain per period on constant capital, trading from drifted positions to the targets.

    ``returns[t]`` runs from the execution after signal ``t`` to the execution after signal ``t + 1``; the
    caller owns that delay. The last period also pays for closing everything. A held asset without a return is an error, not a zero.
    """
    if weights.shape != returns.shape:
        raise ValueError(f"weights {weights.shape} do not match returns {returns.shape}")
    if not (cost_per_side >= 0.0 and borrow_per_period >= 0.0):
        raise ValueError("costs must not be negative")
    if not np.isfinite(weights).all():
        raise ValueError("weights must be finite")
    held = weights != 0.0
    if not np.isfinite(returns[held]).all():
        raise ValueError("a held asset has no return")
    gains = np.where(held, returns, 0.0)
    drifted = weights * (1.0 + gains)
    before = np.vstack([np.zeros(weights.shape[1]), drifted[:-1]])
    traded = np.abs(weights - before).sum(axis=1)
    if len(traded):
        traded[-1] += np.abs(drifted[-1]).sum()
    borrowed = -np.minimum(weights, 0.0).sum(axis=1)
    return (weights * gains).sum(axis=1) - cost_per_side * traded - borrow_per_period * borrowed


def shuffle_outcomes(outcome: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Permute the known outcomes among the assets of each period: a sound training must then find nothing."""
    shuffled = outcome.copy()
    for row in shuffled:
        known = np.flatnonzero(np.isfinite(row))
        row[known] = row[rng.permutation(known)]
    return shuffled
