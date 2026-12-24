from __future__ import annotations

import numpy as np
import pytest

from evo_trader.perp_pilot.daily import build_panel
from evo_trader.perp_pilot.panel import WeeklyPanel, permute_returns
from evo_trader.perp_pilot.portfolio import net_returns
from evo_trader.perp_pilot.synthetic import synthetic_bars


def make_panel(price_return: np.ndarray, **changes: np.ndarray) -> WeeklyPanel:
    """Weeks with 40 contracts each, so every side holds 8."""
    n_weeks, count = price_return.shape
    fields = {
        "weeks": np.datetime64("2020-12-07") + 7 * np.arange(n_weeks),
        "n_symbols": count,
        "n_contracts": np.full(n_weeks, count),
        "symbol_ids": np.tile(np.arange(count), (n_weeks, 1)),
        "feature_ranks": np.zeros((10, n_weeks, count)),
        "price_return": price_return,
        "funding": np.zeros((n_weeks, count)),
        "forced_exit": np.zeros((n_weeks, count), dtype=bool),
        "enterable": np.ones((n_weeks, count), dtype=bool),
    }
    return WeeklyPanel(**{**fields, **changes})


def descending_scores(n_weeks: int, count: int = 40) -> np.ndarray:
    return np.tile(-np.arange(count, dtype=float), (n_weeks, 1))


def test_one_week_pays_entry_and_exit() -> None:
    returns = np.zeros((1, 40))
    returns[0, :8] = 0.10
    returns[0, -8:] = -0.20
    # gross 0.5*0.10 + 0.5*0.20; exit weights 0.55 and 0.40
    expected = 0.15 - 0.001 * (1.0 + 0.95)
    assert net_returns(make_panel(returns), descending_scores(1))[0] == pytest.approx(expected)


def test_long_pays_and_short_receives_positive_funding() -> None:
    funding = np.zeros((1, 40))
    funding[0, :8] = 0.01
    funding[0, -8:] = 0.03
    panel = make_panel(np.zeros((1, 40)), funding=funding)
    net = net_returns(panel, descending_scores(1), cost=0.0)
    assert net[0] == pytest.approx(-0.5 * 0.01 + 0.5 * 0.03)


def test_unchanged_targets_only_pay_for_drift() -> None:
    returns = np.zeros((2, 40))
    returns[0, :8] = 0.10
    net = net_returns(make_panel(returns), descending_scores(2))
    grown = 1.0 + net[0]
    drift = abs(0.5 - 0.55 / grown) + abs(0.5 - 0.5 / grown)
    assert net[0] == pytest.approx(0.05 - 0.001)
    assert net[1] == pytest.approx(-0.001 * (drift + 1.0))


def test_forced_exit_costs_in_its_week_and_reopens_from_cash() -> None:
    forced = np.zeros((2, 40), dtype=bool)
    forced[0, 0] = True
    net = net_returns(make_panel(np.zeros((2, 40)), forced_exit=forced), descending_scores(2))
    weight = 0.5 / 8
    assert net[0] == pytest.approx(-0.001 * (1.0 + weight))
    rest = 1.0 - weight
    drift = rest / (1.0 + net[0]) - rest
    assert net[1] == pytest.approx(-0.001 * (weight + drift + 1.0))


def test_missing_entry_price_stays_in_cash_without_cost() -> None:
    enterable = np.ones((1, 40), dtype=bool)
    enterable[0, 0] = False
    returns = np.zeros((1, 40))
    returns[0, 0] = 9.0
    net = net_returns(make_panel(returns, enterable=enterable), descending_scores(1))
    assert net[0] == pytest.approx(-0.001 * 2 * (1.0 - 0.5 / 8))


def test_too_few_contracts_closes_the_book() -> None:
    panel = make_panel(np.zeros((2, 40)), n_contracts=np.array([40, 39]))
    net = net_returns(panel, descending_scores(2))
    assert net[1] == pytest.approx(-0.001 * 1.0 / (1.0 + net[0]))


def test_ties_are_resolved_by_symbol_order() -> None:
    returns = np.zeros((1, 40))
    returns[0, :8] = 0.10
    net = net_returns(make_panel(returns), np.zeros((1, 40)), cost=0.0)
    assert net[0] == pytest.approx(0.05)


def test_total_loss_ends_the_series() -> None:
    returns = np.zeros((3, 40))
    returns[0, -8:] = 3.0
    returns[1:, :8] = 1.0
    net = net_returns(make_panel(returns), descending_scores(3))
    np.testing.assert_array_equal(net, [-1.0, 0.0, 0.0])


def test_non_finite_scores_are_rejected() -> None:
    scores = descending_scores(1)
    scores[0, 3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        net_returns(make_panel(np.zeros((1, 40))), scores)


def reference_returns(panel: WeeklyPanel, scores: np.ndarray, cost: float) -> np.ndarray:
    """The same rules kept as money amounts per symbol instead of weights."""
    capital, positions, results = 1.0, {}, []
    for week, count in enumerate(panel.n_contracts):
        start = capital
        wanted: dict[int, float] = {}
        slots = sorted(range(count), key=lambda slot: (-scores[week, slot], slot))
        side = count // 5 if count >= 40 else 0
        for slot, amount in [(s, 0.5) for s in slots[:side]] + [
            (s, -0.5) for s in slots[count - side :]
        ]:
            if panel.enterable[week, slot]:
                wanted[slot] = amount * start / side
        by_symbol = {int(panel.symbol_ids[week, slot]): money for slot, money in wanted.items()}
        for symbol in by_symbol.keys() | positions.keys():
            capital -= cost * abs(by_symbol.get(symbol, 0.0) - positions.get(symbol, 0.0))
        positions = {}
        for slot, money in wanted.items():
            capital += money * panel.price_return[week, slot] - money * panel.funding[week, slot]
            value = money * (1.0 + panel.price_return[week, slot])
            if panel.forced_exit[week, slot] or week == len(panel.weeks) - 1:
                capital -= cost * abs(value)
            else:
                positions[int(panel.symbol_ids[week, slot])] = value
        results.append(capital / start - 1.0)
    return np.array(results)


@pytest.mark.parametrize("cost", [0.0, 0.001, 0.002])
def test_matches_an_independent_money_ledger(cost: float) -> None:
    panel = build_panel(synthetic_bars(3))
    shuffled = permute_returns(panel, np.random.default_rng(5))
    for case in (panel, shuffled):
        scores = np.round(np.random.default_rng(4).normal(size=case.symbol_ids.shape), 1)
        np.testing.assert_allclose(
            net_returns(case, scores, cost), reference_returns(case, scores, cost), atol=1e-12
        )
