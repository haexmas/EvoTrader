"""Weekly cross-sections, evaluation windows and the return permutation."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

UNIVERSE_SIZE = 60
FEATURE_NAMES = (
    "ret_7d",
    "ret_28d",
    "ret_84d",
    "vol_28d",
    "funding_7d",
    "funding_28d",
    "turnover_ratio",
    "turnover_median",
    "drawdown_28d",
    "btc_beta_60d",
)
FIRST_TRAIN_WEEK = np.datetime64("2020-12-07")
LAST_TEST_WEEK = np.datetime64("2025-05-12")
LAST_VETO_WEEK = np.datetime64("2026-11-09")
VETO_WEEKS = 78
_WINDOW_STARTS = tuple(
    np.datetime64(day)
    for day in (
        "2022-01-01",
        "2022-07-01",
        "2023-01-01",
        "2023-07-01",
        "2024-01-01",
        "2024-07-01",
        "2025-01-01",
    )
)


@dataclass(frozen=True)
class WeeklyPanel:
    """One row per holding week, one slot per contract, slots in symbol-name order.

    Slots from ``n_contracts[week]`` on are unused. ``feature_ranks`` has shape
    (feature, week, slot); the other two-dimensional arrays are (week, slot).
    """

    weeks: np.ndarray
    n_symbols: int
    n_contracts: np.ndarray
    symbol_ids: np.ndarray
    feature_ranks: np.ndarray
    price_return: np.ndarray
    funding: np.ndarray
    forced_exit: np.ndarray
    enterable: np.ndarray

    def slice(self, start: int, stop: int) -> WeeklyPanel:
        """The holding weeks ``start`` to ``stop - 1``."""
        rows = slice(start, stop)
        return replace(
            self,
            weeks=self.weeks[rows],
            n_contracts=self.n_contracts[rows],
            symbol_ids=self.symbol_ids[rows],
            feature_ranks=self.feature_ranks[:, rows],
            price_return=self.price_return[rows],
            funding=self.funding[rows],
            forced_exit=self.forced_exit[rows],
            enterable=self.enterable[rows],
        )

    @property
    def used(self) -> np.ndarray:
        """Mask of the slots that hold a contract."""
        return np.arange(self.symbol_ids.shape[1]) < self.n_contracts[:, None]


@dataclass(frozen=True)
class Window:
    """Half-open week ranges of one test window; the gap between them is the purged week."""

    train_stop: int
    test_start: int
    test_stop: int


def evaluation_windows(weeks: np.ndarray) -> list[Window]:
    """The seven expanding windows of FR-012 and FR-013, by start day of the week (P-04)."""
    if weeks[0] != FIRST_TRAIN_WEEK or weeks[-1] != LAST_TEST_WEEK:
        raise ValueError(f"panel must span {FIRST_TRAIN_WEEK} to {LAST_TEST_WEEK}")
    if np.any(np.diff(weeks) != np.timedelta64(7, "D")):
        raise ValueError("panel weeks must be consecutive")
    starts = [int(np.searchsorted(weeks, day)) for day in _WINDOW_STARTS]
    stops = [*starts[1:], len(weeks)]
    return [Window(start - 1, start, stop) for start, stop in zip(starts, stops)]


def permute_returns(panel: WeeklyPanel, rng: np.random.Generator) -> WeeklyPanel:
    """Shuffle each week's outcomes among its contracts, features unchanged (FR-015, P-34)."""
    outcomes = {
        name: getattr(panel, name).copy()
        for name in ("price_return", "funding", "forced_exit", "enterable")
    }
    for week, count in enumerate(panel.n_contracts):
        order = rng.permutation(int(count))
        for values in outcomes.values():
            values[week, :count] = values[week, order]
    return replace(panel, **outcomes)
