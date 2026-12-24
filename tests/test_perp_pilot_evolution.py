from __future__ import annotations

from functools import lru_cache

import numpy as np
import pytest

from evo_trader.perp_pilot import evolution
from evo_trader.perp_pilot.arms import (
    ensemble_scores,
    learn_equal,
    learn_ridge,
    run_evo,
    simple_arm_scores,
)
from evo_trader.perp_pilot.daily import build_panel
from evo_trader.perp_pilot.evolution import (
    SearchSettings,
    block_bounds,
    search,
    training_fitness,
)
from evo_trader.perp_pilot.formula import (
    ABS,
    MAX,
    MAX_NODES,
    MUL,
    NEG,
    SUB,
    evaluate,
    random_tree,
    subtree_stop,
    to_text,
)
from evo_trader.perp_pilot.panel import WeeklyPanel, permute_returns, evaluation_windows
from evo_trader.perp_pilot.planted import KNOWN_FORMULA, calibrate_strength, plant_signal
from evo_trader.perp_pilot.portfolio import net_returns
from evo_trader.perp_pilot.statistics import sharpe
from evo_trader.perp_pilot.synthetic import synthetic_bars


@lru_cache(maxsize=1)
def shuffled_panel() -> WeeklyPanel:
    return permute_returns(build_panel(synthetic_bars(5)), np.random.default_rng(6))


def is_well_formed(formula: tuple[int, ...]) -> bool:
    return len(formula) <= MAX_NODES and subtree_stop(formula, 0) == len(formula)


def test_formula_text_and_value_agree() -> None:
    ranks = np.random.default_rng(0).uniform(-1, 1, (10, 3, 5))
    formula = (SUB, ABS, 0, MAX, NEG, 3, 12)
    assert to_text(formula) == "sub(abs(ret_7d), max(neg(vol_28d), 0.5))"
    expected = np.abs(ranks[0]) - np.maximum(-ranks[3], 0.5)
    np.testing.assert_array_equal(evaluate(formula, ranks), expected)


def test_random_trees_and_offspring_stay_within_the_limits() -> None:
    rng = np.random.default_rng(1)
    population = [random_tree(rng, i % 4 + 1, bool(i // 4 % 2)) for i in range(200)]
    assert all(is_well_formed(formula) for formula in population)
    children = [evolution._offspring(population, rng) for _ in range(2000)]
    assert all(is_well_formed(formula) for formula in children)


def test_training_fitness_follows_the_specified_formula() -> None:
    train = shuffled_panel().slice(0, 57)
    formula = (MUL, 0, 3)
    net = net_returns(train, evaluate(formula, train.feature_ranks))
    np.testing.assert_array_equal(block_bounds(57), [0, 15, 29, 43, 57])
    ratios = np.array([sharpe(part) for part in np.array_split(net, 4)])
    expected = ratios.mean() - 0.5 * ratios.std(ddof=1) - 0.02 * 3
    assert training_fitness(formula, train) == pytest.approx(expected)


@pytest.mark.parametrize("formula", [(10,), (SUB, 2, 2), (MAX, 0, 13)])
def test_constant_formulas_are_invalid(formula: tuple[int, ...]) -> None:
    assert training_fitness(formula, shuffled_panel().slice(0, 57)) == -np.inf


def test_search_is_repeatable_and_returns_its_best_formula() -> None:
    train = shuffled_panel().slice(0, 57)
    first = search(train, 1, 1, SearchSettings(generations=4))
    assert first == search(train, 1, 1, SearchSettings(generations=4))
    assert first != search(train, 1, 2, SearchSettings(generations=4))
    assert first.fitness == training_fitness(first.formula, train)


def test_test_period_outcomes_do_not_reach_the_arms() -> None:
    panel = shuffled_panel()
    windows = evaluation_windows(panel.weeks)[:1]
    price_return = panel.price_return.copy()
    price_return[windows[0].train_stop :] = 0.5
    changed = WeeklyPanel(**{**panel.__dict__, "price_return": price_return})
    before, _ = run_evo(panel, windows, settings=SearchSettings(generations=2))
    after, _ = run_evo(changed, windows, settings=SearchSettings(generations=2))
    np.testing.assert_array_equal(before, after)
    simple = simple_arm_scores(changed, windows)
    for name, scores in simple_arm_scores(panel, windows).items():
        np.testing.assert_array_equal(scores, simple[name])


def test_linear_arms_learn_a_planted_linear_signal() -> None:
    panel = shuffled_panel()
    lifted = panel.price_return - 0.05 * panel.feature_ranks[4]
    train = WeeklyPanel(**{**panel.__dict__, "price_return": lifted}).slice(0, 107)
    weights = learn_ridge(train)
    assert np.argmax(np.abs(weights)) == 4
    assert weights[4] < 0
    assert learn_equal(train)[4] == -0.1


def test_ensemble_averages_ranks() -> None:
    panel = shuffled_panel().slice(0, 3)
    scores = ensemble_scores([(0,), (NEG, 0)], panel)
    np.testing.assert_allclose(scores, 0.0, atol=1e-12)


def test_planted_signal_reaches_the_target_sharpe() -> None:
    panel = shuffled_panel()
    windows = evaluation_windows(panel.weeks)
    strength = calibrate_strength([panel], windows)
    planted = plant_signal(panel, strength)
    test_part = planted.slice(windows[0].test_start, windows[-1].test_stop)
    net = net_returns(test_part, evaluate(KNOWN_FORMULA, test_part.feature_ranks))
    assert sharpe(net) == pytest.approx(3.0, abs=0.011)
