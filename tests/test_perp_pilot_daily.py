from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from evo_trader.perp_pilot.daily import (
    DailyBars,
    build_panel,
    cross_section_rank,
    funding_by_day,
)
from evo_trader.perp_pilot.panel import FEATURE_NAMES, permute_returns, evaluation_windows
from evo_trader.perp_pilot.synthetic import synthetic_bars

FIRST_DAY = np.datetime64("2020-08-01")
LAST_WEEK = np.datetime64("2020-12-14")
MONDAY = int((np.datetime64("2020-12-07") - FIRST_DAY).astype(int))


def simple_bars(n_contracts: int = 62) -> DailyBars:
    """Every contract trades every day; turnover rises with the contract number."""
    dates = np.arange(FIRST_DAY, LAST_WEEK + np.timedelta64(7, "D"))
    shape = (len(dates), n_contracts)
    rng = np.random.default_rng(2)
    close = 50.0 * np.exp(np.cumsum(rng.normal(0, 0.03, shape), axis=0))
    volume = (6e6 + 1e6 * np.arange(n_contracts)) / close
    symbols = tuple(sorted(["BTCUSDT", *(f"S{i:02d}USDT" for i in range(n_contracts - 1))]))
    return DailyBars(dates, symbols, close, volume, np.full(shape, 0.0001))


def slot_of(panel, week: int, contract: int) -> int:
    return list(panel.symbol_ids[week, : panel.n_contracts[week]]).index(contract)


def feature(panel, name: str, week: int) -> np.ndarray:
    return panel.feature_ranks[FEATURE_NAMES.index(name), week, : panel.n_contracts[week]]


def test_universe_takes_the_sixty_largest_by_turnover() -> None:
    panel = build_panel(simple_bars(), LAST_WEEK)
    np.testing.assert_array_equal(panel.symbol_ids[0], np.arange(2, 62))


def test_signal_ends_on_saturday_and_trade_runs_from_sunday_close() -> None:
    bars = simple_bars()
    panel = build_panel(bars, LAST_WEEK)
    members = panel.symbol_ids[0]
    momentum = bars.close[MONDAY - 2] / bars.close[MONDAY - 9] - 1
    np.testing.assert_allclose(
        feature(panel, "ret_7d", 0), cross_section_rank(momentum[members])
    )
    held = bars.close[MONDAY + 6] / bars.close[MONDAY - 1] - 1
    np.testing.assert_allclose(panel.price_return[0], held[members])
    np.testing.assert_allclose(panel.funding[0], 7 * 0.0001)


def test_beta_and_volatility_match_direct_formulas() -> None:
    bars = simple_bars()
    panel = build_panel(bars, LAST_WEEK)
    returns = bars.close[1:] / bars.close[:-1] - 1
    end = MONDAY - 2
    market = returns[end - 60 : end, bars.symbols.index("BTCUSDT")]
    window = returns[end - 60 : end]
    slope = np.array([np.polyfit(market, column, 1)[0] for column in window.T])
    members = panel.symbol_ids[0]
    np.testing.assert_allclose(
        feature(panel, "btc_beta_60d", 0), cross_section_rank(slope[members])
    )
    spread = returns[end - 28 : end].std(axis=0, ddof=1)
    np.testing.assert_allclose(feature(panel, "vol_28d", 0), cross_section_rank(spread[members]))


def test_frozen_contract_leaves_the_universe() -> None:
    bars = simple_bars()
    volume = bars.volume.copy()
    volume[MONDAY - 3 :, 61] = 0.0
    panel = build_panel(replace(bars, volume=volume), LAST_WEEK)
    assert 61 not in panel.symbol_ids[0]


def test_halt_during_the_week_exits_at_the_last_traded_price() -> None:
    bars = simple_bars()
    volume = bars.volume.copy()
    volume[MONDAY + 3 :, 61] = 0.0
    panel = build_panel(replace(bars, volume=volume), LAST_WEEK)
    slot = slot_of(panel, 0, 61)
    expected = bars.close[MONDAY + 2, 61] / bars.close[MONDAY - 1, 61] - 1
    assert panel.forced_exit[0, slot]
    assert panel.price_return[0, slot] == pytest.approx(expected)
    assert panel.funding[0, slot] == pytest.approx(3 * 0.0001)


def test_short_gap_exits_at_the_next_price_and_blocks_reentry() -> None:
    bars = simple_bars()
    volume = bars.volume.copy()
    volume[MONDAY + 6, 61] = 0.0
    panel = build_panel(replace(bars, volume=volume), LAST_WEEK)
    slot = slot_of(panel, 0, 61)
    expected = bars.close[MONDAY + 7, 61] / bars.close[MONDAY - 1, 61] - 1
    assert panel.forced_exit[0, slot]
    assert panel.price_return[0, slot] == pytest.approx(expected)
    assert not panel.enterable[1, slot_of(panel, 1, 61)]


def test_gap_at_the_final_exit_falls_back_to_the_previous_price() -> None:
    bars = simple_bars()
    volume = bars.volume.copy()
    volume[-1, 61] = 0.0
    panel = build_panel(replace(bars, volume=volume), LAST_WEEK)
    slot = slot_of(panel, 1, 61)
    expected = bars.close[-2, 61] / bars.close[MONDAY + 6, 61] - 1
    assert panel.price_return[1, slot] == pytest.approx(expected)


def test_bars_after_the_cutoff_are_refused() -> None:
    with pytest.raises(ValueError, match="FR-002"):
        build_panel(simple_bars(), LAST_WEEK - np.timedelta64(7, "D"))


def test_later_data_never_changes_earlier_signals() -> None:
    bars = synthetic_bars(8)
    panel = build_panel(bars)
    week = 100
    cut = int((panel.weeks[week] - bars.dates[0]).astype(int))
    close, volume = bars.close.copy(), bars.volume.copy()
    close[cut:] *= np.random.default_rng(1).uniform(0.1, 9.0, close[cut:].shape)
    volume[cut:, ::3] = 0.0
    changed = build_panel(replace(bars, close=close, volume=volume))
    np.testing.assert_array_equal(
        panel.symbol_ids[: week + 1], changed.symbol_ids[: week + 1]
    )
    np.testing.assert_array_equal(
        panel.feature_ranks[:, : week + 1], changed.feature_ranks[:, : week + 1]
    )
    assert not np.array_equal(panel.feature_ranks[:, week + 1 :], changed.feature_ranks[:, week + 1 :])


@pytest.mark.parametrize("unit", ["D", "ns"])
def test_funding_at_midnight_belongs_to_the_ending_day(unit: str) -> None:
    dates = np.arange(np.datetime64("2021-01-01"), np.datetime64("2021-01-04"))
    dates = dates.astype(f"datetime64[{unit}]")
    times = np.array(
        ["2021-01-02T00:00:00.014", "2021-01-02T08:00:00.000", "2021-01-02T23:59:59.990"],
        dtype="datetime64[ms]",
    )
    np.testing.assert_allclose(
        funding_by_day(times, np.array([1.0, 2.0, 4.0]), dates), [1.0, 6.0, 0.0]
    )


def test_ranks_average_ties_and_neutralise_missing_values() -> None:
    np.testing.assert_allclose(
        cross_section_rank(np.array([5.0, 1.0, np.nan, 5.0])), [0.5, -1.0, 0.0, 0.5]
    )


def test_windows_match_the_specification() -> None:
    weeks = np.arange(np.datetime64("2020-12-07"), np.datetime64("2025-05-13"), np.timedelta64(7, "D"))
    windows = evaluation_windows(weeks)
    assert len(windows) == 7
    assert sum(window.test_stop - window.test_start for window in windows) == 176
    assert str(weeks[windows[0].test_start]) == "2022-01-03"
    assert all(window.train_stop == window.test_start - 1 for window in windows)


def test_permutation_keeps_each_weeks_outcomes_together() -> None:
    panel = build_panel(synthetic_bars(8))
    shuffled = permute_returns(panel, np.random.default_rng(0))
    np.testing.assert_array_equal(panel.feature_ranks, shuffled.feature_ranks)
    assert not np.array_equal(panel.price_return, shuffled.price_return)

    def packages(case, week: int) -> list[tuple[float, float, bool, bool]]:
        rows = (case.price_return, case.funding, case.forced_exit, case.enterable)
        return sorted(zip(*(row[week].tolist() for row in rows)))

    for week in range(0, len(panel.weeks), 10):
        assert packages(panel, week) == packages(shuffled, week)
