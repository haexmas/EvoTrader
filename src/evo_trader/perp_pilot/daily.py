"""Turn daily bars and funding into weekly cross-sections (FR-002 to FR-004, FR-007).

A bar dated ``d`` closes at 00:00 UTC of ``d + 1`` (P-01). For the Monday with bar index
``m`` the trade price is therefore ``close[m - 1]`` and the last signal bar is ``m - 2``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from evo_trader.perp_pilot.panel import (
    FEATURE_NAMES,
    FIRST_TRAIN_WEEK,
    LAST_TEST_WEEK,
    UNIVERSE_SIZE,
    WeeklyPanel,
)

MIN_HISTORY_DAYS = 90
MIN_MEDIAN_TURNOVER = 5e6
MEDIAN_DAYS = 30
MIN_WINDOW_COVERAGE = 0.75
MAX_GAP_DAYS = 7
BTC_SYMBOL = "BTCUSDT"
_DAY = np.timedelta64(1, "D")


@dataclass(frozen=True)
class DailyBars:
    """Consecutive UTC days by contract, contracts in ascending symbol order.

    ``funding[d]`` sums the rates paid after 00:00 of day ``d`` up to and including 00:00 of
    the next day. A day without volume counts as a day without price and funding (FR-001).
    """

    dates: np.ndarray
    symbols: tuple[str, ...]
    close: np.ndarray
    volume: np.ndarray
    funding: np.ndarray

    def __post_init__(self) -> None:
        shape = (len(self.dates), len(self.symbols))
        if not self.close.shape == self.volume.shape == self.funding.shape == shape:
            raise ValueError(f"daily arrays must have shape {shape}")
        if np.any(np.diff(self.dates) != _DAY):
            raise ValueError("dates must be consecutive days")
        if list(self.symbols) != sorted(set(self.symbols)):
            raise ValueError("symbols must be unique and sorted")
        if BTC_SYMBOL not in self.symbols:
            raise ValueError(f"{BTC_SYMBOL} is required for the beta feature")
        traded = self.volume > 0
        if not np.all(np.isfinite(self.close[traded]) & (self.close[traded] > 0)):
            raise ValueError("traded days need a positive close")
        if not np.all(np.isfinite(self.funding[traded])):
            raise ValueError("traded days need finite funding")


def funding_by_day(times: np.ndarray, rates: np.ndarray, dates: np.ndarray) -> np.ndarray:
    """Sum funding events into the day whose bar they close; times snap to full hours (P-06)."""
    hours = (times.astype("datetime64[ms]") + np.timedelta64(30, "m")).astype("datetime64[h]")
    days = (hours - np.timedelta64(1, "h")).astype("datetime64[D]")
    position = (days - dates[0].astype("datetime64[D]")).astype(np.int64)
    inside = (position >= 0) & (position < len(dates))
    return np.bincount(position[inside], weights=rates[inside], minlength=len(dates))


def cross_section_rank(values: np.ndarray) -> np.ndarray:
    """Ranks scaled to -1..1, ties averaged, 0 where a value is missing (P-15, P-16)."""
    ranks = np.zeros(len(values))
    known = np.isfinite(values)
    count = int(known.sum())
    if count < 2:
        return ranks
    _, inverse, sizes = np.unique(values[known], return_inverse=True, return_counts=True)
    mean_place = np.cumsum(sizes) - (sizes + 1) / 2
    ranks[known] = 2.0 * mean_place[inverse] / (count - 1) - 1.0
    return ranks


class _Signals:
    """Rolling inputs of the features, with untraded days as NaN."""

    def __init__(self, bars: DailyBars) -> None:
        traded = bars.volume > 0
        self.close = np.where(traded, bars.close, np.nan)
        self.funding = np.where(traded, bars.funding, np.nan)
        self.turnover = self.close * np.where(traded, bars.volume, np.nan)
        self.returns = np.full_like(self.close, np.nan)
        self.returns[1:] = self.close[1:] / self.close[:-1] - 1.0
        self.history = traded.cumsum(axis=0)
        rows = np.where(traded, np.arange(len(traded))[:, None], -1)
        self.last_traded = np.maximum.accumulate(rows, axis=0)

    @staticmethod
    def _window(values: np.ndarray, end: int, days: int) -> np.ndarray:
        """The ``days`` rows up to ``end``; contracts with too many gaps become all NaN."""
        window = values[max(0, end - days + 1) : end + 1]
        covered = np.isfinite(window).sum(axis=0) >= MIN_WINDOW_COVERAGE * days
        return np.where(covered, window, np.nan)

    def median_turnover(self, end: int, contracts: np.ndarray) -> np.ndarray:
        return _quiet(np.nanmedian, self._window(self.turnover[:, contracts], end, MEDIAN_DAYS))

    def _change(self, end: int, days: int, contracts: np.ndarray) -> np.ndarray:
        """Return since the last price at or before ``days`` earlier."""
        window = self._window(self.close[:, contracts], end, days)
        covered = np.isfinite(window).any(axis=0)
        anchor = self.last_traded[end - days, contracts]
        start = np.where(anchor >= 0, self.close[anchor, contracts], np.nan)
        return np.where(covered, self.close[end, contracts] / start - 1.0, np.nan)

    def _beta(self, end: int, contracts: np.ndarray, btc: int) -> np.ndarray:
        market = self.returns[:, [btc]]
        own = np.where(np.isfinite(market), self.returns[:, contracts], np.nan)
        own = self._window(own, end, 60)
        market = np.where(np.isfinite(own), market[end - 59 : end + 1], np.nan)
        market = market - _quiet(np.nanmean, market)
        slope = np.nansum(market * own, axis=0) / _quiet(np.nansum, market**2, zero_as_nan=True)
        return np.where(contracts == btc, 1.0, slope)

    def features(self, end: int, contracts: np.ndarray, btc: int) -> np.ndarray:
        """Raw features in the order of FEATURE_NAMES, all known at the close of bar ``end``."""
        close = self.close[:, contracts]
        turnover = self.turnover[:, contracts]
        funding = self.funding[:, contracts]
        returns = self._window(self.returns[:, contracts], end, 28)
        return np.stack(
            [
                self._change(end, 7, contracts),
                self._change(end, 28, contracts),
                self._change(end, 84, contracts),
                _quiet(np.nanstd, returns, ddof=1),
                _quiet(np.nansum, self._window(funding, end, 7), keep_missing=True),
                _quiet(np.nansum, self._window(funding, end, 28), keep_missing=True),
                _quiet(np.nanmean, self._window(turnover, end, 7))
                / _quiet(np.nanmean, self._window(turnover, end, 28)),
                self.median_turnover(end, contracts),
                close[end] / _quiet(np.nanmax, self._window(close, end, 28)) - 1.0,
                self._beta(end, contracts, btc),
            ]
        )


def _quiet(reduce, values, *, keep_missing=False, zero_as_nan=False, **options) -> np.ndarray:
    """A NaN-aware column reduction without NumPy's warnings about all-NaN columns."""
    missing = ~np.isfinite(values).any(axis=0)
    result = reduce(np.where(missing, 0.0, values), axis=0, **options)
    if zero_as_nan:
        return np.where(missing | (result == 0.0), np.nan, result)
    return np.where(missing & (keep_missing or reduce is not np.nansum), np.nan, result)


def _exit_bar(traded: np.ndarray, entry: int, planned: int) -> int:
    """Bar whose close ends the position: the planned one, the next one after a short gap,
    or the last one before a halt."""
    if traded[planned]:
        return planned
    later = np.flatnonzero(traded[planned + 1 : planned + 1 + MAX_GAP_DAYS])
    if len(later):
        return planned + 1 + int(later[0])
    return entry + int(np.flatnonzero(traded[entry : planned + 1])[-1])


def build_panel(bars: DailyBars, last_week: np.datetime64 = LAST_TEST_WEEK) -> WeeklyPanel:
    """Weekly universe, feature ranks and outcomes from the first training week on."""
    if bars.dates[-1] >= last_week + 7 * _DAY:
        raise ValueError("bars after the final exit must not be loaded (FR-002)")
    weeks = np.arange(FIRST_TRAIN_WEEK, last_week + _DAY, 7 * _DAY)
    first = int((weeks[0] - bars.dates[0]) / _DAY)
    if first - 2 < 84 or bars.dates[-1] != last_week + 6 * _DAY:
        raise ValueError("bars must cover 86 days before the first week and the last week")

    signals = _Signals(bars)
    traded = bars.volume > 0
    paid = np.where(traded, bars.funding, 0.0)
    btc = bars.symbols.index(BTC_SYMBOL)
    shape = (len(weeks), UNIVERSE_SIZE)
    counts = np.zeros(len(weeks), dtype=np.int64)
    symbol_ids = np.zeros(shape, dtype=np.int64)
    ranks = np.zeros((len(FEATURE_NAMES), *shape))
    price_return, funding = np.zeros(shape), np.zeros(shape)
    forced_exit, enterable = np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool)
    everything = np.arange(len(bars.symbols))

    for week in range(len(weeks)):
        monday = first + 7 * week
        end = monday - 2
        median = signals.median_turnover(end, everything)
        eligible = np.flatnonzero(
            traded[end]
            & (signals.history[end] >= MIN_HISTORY_DAYS)
            & (np.nan_to_num(median) >= MIN_MEDIAN_TURNOVER)
        )
        largest = np.argsort(-median[eligible], kind="stable")[:UNIVERSE_SIZE]
        members = np.sort(eligible[largest])
        counts[week] = len(members)
        symbol_ids[week, : len(members)] = members
        if len(members) == 0:
            continue
        for index, values in enumerate(signals.features(end, members, btc)):
            ranks[index, week, : len(members)] = cross_section_rank(values)

        for slot, contract in enumerate(members):
            entry, planned = monday - 1, monday + 6
            if not traded[entry, contract]:
                continue
            exit_bar = _exit_bar(traded[:, contract], entry, planned)
            enterable[week, slot] = True
            forced_exit[week, slot] = exit_bar != planned
            price_return[week, slot] = (
                bars.close[exit_bar, contract] / bars.close[entry, contract] - 1.0
            )
            funding[week, slot] = paid[monday : exit_bar + 1, contract].sum()

    return WeeklyPanel(
        weeks=weeks,
        n_symbols=len(bars.symbols),
        n_contracts=counts,
        symbol_ids=symbol_ids,
        feature_ranks=ranks,
        price_return=price_return,
        funding=funding,
        forced_exit=forced_exit,
        enterable=enterable,
    )
