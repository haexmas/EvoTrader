from __future__ import annotations

import math

import numpy as np
import pytest

from evo_trader.perp_pilot.decision import Gate, Outcome, decide, evaluate_gates, is_testable
from evo_trader.perp_pilot.statistics import (
    mean_interval,
    paired_p_value,
    permutation_p_value,
    sharpe,
    sharpe_interval,
)

WEEKS = np.arange(np.datetime64("2022-01-03"), np.datetime64("2025-05-13"), np.timedelta64(7, "D"))
RNG = np.random.default_rng(0)
NOISE = RNG.normal(0, 0.01, len(WEEKS))
STRONG = 0.005 + NOISE
FLAT = RNG.normal(0, 0.01, len(WEEKS))
FLAT = FLAT - FLAT.mean()


def gates(evo=STRONG, ridge=FLAT, simple=FLAT, stress=STRONG, permuted=None):
    returns = {"EVO": evo, "RIDGE": ridge, "EQUAL": simple, "FUNDING": simple}
    return evaluate_gates(WEEKS, returns, stress, np.zeros(99) if permuted is None else permuted)


def failed(result: dict[str, Gate]) -> set[str]:
    return {name for name, gate in result.items() if not gate.passed}


def forbidden_veto() -> float:
    raise AssertionError("the veto period must not be loaded")


def test_strong_result_passes_every_gate() -> None:
    assert failed(gates()) == set()


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"ridge": STRONG}, {"G2"}),
        ({"simple": 0.02 + NOISE}, {"G4"}),
        ({"stress": -STRONG}, {"G5"}),
        ({"permuted": np.array([99.0] * 5 + [0.0] * 94)}, {"G3"}),
    ],
)
def test_each_gate_can_fail_alone(changes: dict, expected: set[str]) -> None:
    assert failed(gates(**changes)) == expected


def test_breadth_fails_without_the_best_weeks() -> None:
    lucky = np.full(len(WEEKS), -0.0001)
    lucky[::20] = 0.05
    assert "G6" in failed(gates(evo=lucky))


def test_veto_is_only_loaded_after_all_gates_pass() -> None:
    result = gates()
    assert decide(result, lambda: 0.001) is Outcome.GO_FORWARD
    assert decide(result, lambda: 0.0) is Outcome.STOP_EVOLUTION
    for name in result:
        one_failed = {**result, name: Gate(False, {})}
        assert decide(one_failed, forbidden_veto) is Outcome.STOP_EVOLUTION


def test_sixteen_of_twenty_detections_are_needed() -> None:
    assert is_testable(np.arange(20) < 16)
    assert not is_testable(np.arange(20) < 15)


def test_sharpe_is_annualised_from_weeks() -> None:
    values = np.array([0.01, 0.03, -0.01, 0.02])
    assert sharpe(values) == pytest.approx(values.mean() / values.std(ddof=1) * math.sqrt(52))
    assert math.isnan(sharpe(np.zeros(5)))


def test_permutation_p_value_counts_ties() -> None:
    assert permutation_p_value(1.0, np.array([1.0, *[0.0] * 98])) == pytest.approx(0.02)


def test_bootstrap_brackets_the_estimate_and_orders_p_values() -> None:
    low, high = mean_interval(STRONG)
    assert low < STRONG.mean() < high
    low, high = sharpe_interval(STRONG)
    assert low < sharpe(STRONG) < high
    assert paired_p_value(STRONG, FLAT) < 0.05 < paired_p_value(FLAT, STRONG)


def test_paired_test_rejects_a_true_null_at_about_its_level() -> None:
    rng = np.random.default_rng(7)
    p_values = [paired_p_value(rng.normal(size=176), rng.normal(size=176)) for _ in range(60)]
    assert np.mean(np.array(p_values) <= 0.05) <= 0.17
    assert 0.35 < np.mean(p_values) < 0.65
