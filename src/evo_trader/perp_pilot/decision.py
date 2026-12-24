"""Gates G1 to G6 and the four possible outcomes (FR-018 to FR-021)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum

import numpy as np

from evo_trader.perp_pilot.statistics import paired_p_value, permutation_p_value, sharpe

MIN_SHARPE = 1.5
MAX_P_VALUE = 0.05
MIN_DETECTIONS = 16
PLANTED_DATASETS = 20
PERMUTATIONS = 99
_BEST_WEEKS_REMOVED = 9
_YEARS = (2022, 2023, 2024, 2025)


class Outcome(str, Enum):
    GO_FORWARD = "GO_FORWARD"
    STOP_EVOLUTION = "STOP_EVOLUTION"
    STOP_NOT_TESTABLE = "STOP_NOT_TESTABLE"
    INVALID = "INVALID"


@dataclass(frozen=True)
class Gate:
    passed: bool
    values: Mapping[str, float]


def gate_tradability(evo: np.ndarray) -> Gate:
    """G1."""
    ratio = float(sharpe(evo))
    return Gate(ratio >= MIN_SHARPE, {"sharpe": ratio})


def gate_added_value(evo: np.ndarray, ridge: np.ndarray) -> Gate:
    """G2."""
    p_value = paired_p_value(evo, ridge)
    return Gate(p_value <= MAX_P_VALUE, {"p_value": p_value})


def detection(evo: np.ndarray, ridge: np.ndarray) -> dict[str, bool | float]:
    """Whether returns on a planted data set pass both G1 and G2, with the two values."""
    tradability, added_value = gate_tradability(evo), gate_added_value(evo, ridge)
    return {
        "detected": tradability.passed and added_value.passed,
        "evo_sharpe": tradability.values["sharpe"],
        "p_value_against_ridge": added_value.values["p_value"],
    }


def evaluate_gates(
    weeks: np.ndarray,
    returns: Mapping[str, np.ndarray],
    evo_stress: np.ndarray,
    permuted_sharpes: np.ndarray,
) -> dict[str, Gate]:
    """All six gates; ``returns`` holds the net test returns by arm."""
    if len(permuted_sharpes) != PERMUTATIONS:
        raise ValueError(f"expected {PERMUTATIONS} permutations, got {len(permuted_sharpes)}")
    evo = returns["EVO"]
    ratio = float(sharpe(evo))
    luck = permutation_p_value(ratio, permuted_sharpes)
    simple = {name: float(sharpe(returns[name])) for name in ("EQUAL", "FUNDING")}
    years = weeks.astype("datetime64[Y]").astype(int) + 1970
    yearly = {str(year): float(evo[years == year].mean()) for year in _YEARS}
    without_best = float(np.sort(evo)[:-_BEST_WEEKS_REMOVED].mean())
    stress = float(evo_stress.mean())
    return {
        "G1": gate_tradability(evo),
        "G2": gate_added_value(evo, returns["RIDGE"]),
        "G3": Gate(luck <= MAX_P_VALUE, {"p_value": luck}),
        "G4": Gate(all(ratio > other for other in simple.values()), {"EVO": ratio, **simple}),
        "G5": Gate(stress > 0, {"mean_net_return": stress}),
        "G6": Gate(
            sum(mean > 0 for mean in yearly.values()) >= 3 and without_best > 0,
            {**yearly, "without_best_weeks": without_best},
        ),
    }


def is_testable(detected: np.ndarray) -> bool:
    """Whether enough planted data sets passed both G1 and G2 (user story 1)."""
    if len(detected) != PLANTED_DATASETS:
        raise ValueError(f"expected {PLANTED_DATASETS} data sets, got {len(detected)}")
    return int(np.count_nonzero(detected)) >= MIN_DETECTIONS


def decide(gates: Mapping[str, Gate], load_veto_mean: Callable[[], float]) -> Outcome:
    """Final outcome; the veto period is only loaded once every gate has passed (FR-020)."""
    if set(gates) != {"G1", "G2", "G3", "G4", "G5", "G6"}:
        raise ValueError("exactly the gates G1 to G6 are required")
    if not all(gate.passed for gate in gates.values()):
        return Outcome.STOP_EVOLUTION
    return Outcome.GO_FORWARD if load_veto_mean() > 0 else Outcome.STOP_EVOLUTION
