"""The three steps of the study: preflight, main run and veto look (FR-015 to FR-021).

Each step returns a JSON-ready result and touches no files. Only the caller decides which
data is loaded, so the veto period cannot enter the first two steps.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence

import numpy as np

from evo_trader.perp_pilot.arms import (
    choose_ridge_penalty,
    ensemble_scores,
    evaluation_returns,
    learn_equal,
    learn_ridge,
    linear_arm_scores,
    run_evo,
    simple_arm_scores,
)
from evo_trader.perp_pilot.checks import (
    future_is_ignored,
    net_equals_gross_without_cost,
    weights_are_balanced,
)
from evo_trader.perp_pilot.daily import DailyBars, build_panel
from evo_trader.perp_pilot.decision import (
    PERMUTATIONS,
    PLANTED_DATASETS,
    Gate,
    Outcome,
    decide,
    evaluate_gates,
    gate_added_value,
    gate_tradability,
    is_testable,
)
from evo_trader.perp_pilot.evolution import START_VALUES, Found
from evo_trader.perp_pilot.formula import Formula, to_text
from evo_trader.perp_pilot.panel import (
    FEATURE_NAMES,
    LAST_VETO_WEEK,
    VETO_WEEKS,
    WeeklyPanel,
    Window,
    evaluation_windows,
    permute_returns,
)
from evo_trader.perp_pilot.planted import calibrate_strength, known_scores, plant_signal
from evo_trader.perp_pilot.portfolio import BASE_COST, STRESS_COST, net_returns
from evo_trader.perp_pilot.statistics import (
    PERMUTATION_STREAM,
    PLANTED_STREAM,
    mean_interval,
    seeded_rng,
    sharpe,
    sharpe_interval,
)

Mapper = Callable[..., Iterable[Found]]
Result = dict[str, object]


def _formula_rows(found: Sequence[Found]) -> list[Result]:
    """Selected formulas in the order of the searches: by window, then by start value."""
    return [
        {
            "window": index // len(START_VALUES) + 1,
            "start_value": START_VALUES[index % len(START_VALUES)],
            "formula": to_text(result.formula),
            "tokens": [int(token) for token in result.formula],
            "nodes": len(result.formula),
            "training_fitness": float(result.fitness),
        }
        for index, result in enumerate(found)
    ]


def _summary(returns: np.ndarray) -> Result:
    return {
        "sharpe": float(sharpe(returns)),
        "sharpe_interval": sharpe_interval(returns),
        "mean_weekly_net_return": float(returns.mean()),
        "mean_interval": mean_interval(returns),
        "weekly_net_returns": returns.tolist(),
    }


def _technical_checks(
    bars: DailyBars, panel: WeeklyPanel, shuffled: WeeklyPanel, mapper: Mapper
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


def _detect(planted: WeeklyPanel, windows: Sequence[Window], mapper: Mapper) -> Result:
    """Whether the evolution passes G1 and G2 on one planted data set."""
    scores, found = run_evo(planted, windows, mapper)
    evo = evaluation_returns(planted, windows, scores, BASE_COST)
    ridge = linear_arm_scores(learn_ridge, planted, windows)
    tradability = gate_tradability(evo)
    added_value = gate_added_value(evo, evaluation_returns(planted, windows, ridge, BASE_COST))
    return {
        "detected": tradability.passed and added_value.passed,
        "evo_sharpe": tradability.values["sharpe"],
        "p_value_against_ridge": added_value.values["p_value"],
        "formulas": _formula_rows(found),
    }


def run_preflight(bars: DailyBars, mapper: Mapper = map) -> Result:
    """Technical checks, then the detection of a planted signal (FR-016 to FR-018)."""
    panel = build_panel(bars)
    windows = evaluation_windows(panel.weeks)
    shuffled = [
        permute_returns(panel, seeded_rng(PLANTED_STREAM, number))
        for number in range(1, PLANTED_DATASETS + 1)
    ]
    strength = calibrate_strength(shuffled, windows)  # before any evolution (P-37)
    checks = _technical_checks(bars, panel, shuffled[0], mapper)
    if not all(checks.values()):
        return {"checks": checks, "outcome": Outcome.INVALID.value}

    datasets = [_detect(plant_signal(each, strength), windows, mapper) for each in shuffled]
    detected = np.array([dataset["detected"] for dataset in datasets])
    return {
        "checks": checks,
        "planted_strength": strength,
        "detections": int(detected.sum()),
        "datasets": datasets,
        "outcome": None if is_testable(detected) else Outcome.STOP_NOT_TESTABLE.value,
    }


def _permuted_sharpe(
    panel: WeeklyPanel, windows: Sequence[Window], number: int, mapper: Mapper
) -> float:
    shuffled = permute_returns(panel, seeded_rng(PERMUTATION_STREAM, number))
    scores, _ = run_evo(shuffled, windows, mapper)
    return float(sharpe(evaluation_returns(shuffled, windows, scores, BASE_COST)))


def _learned_rules(panel: WeeklyPanel, windows: Sequence[Window]) -> list[Result]:
    """What the two linear arms chose per window, for the report."""
    rows = []
    for number, window in enumerate(windows, start=1):
        train = panel.slice(0, window.train_stop)
        signs = np.sign(learn_equal(train)).astype(int).tolist()
        rows.append(
            {
                "window": number,
                "ridge_penalty": choose_ridge_penalty(train),
                "equal_signs": dict(zip(FEATURE_NAMES, signs)),
            }
        )
    return rows


def run_main(bars: DailyBars, mapper: Mapper = map) -> Result:
    """All arms and gates on real outcomes; ``outcome`` stays open while only the veto is left."""
    panel = build_panel(bars)
    windows = evaluation_windows(panel.weeks)
    evo_scores, found = run_evo(panel, windows, mapper)
    scores = {"EVO": evo_scores, **simple_arm_scores(panel, windows)}
    base, stress = (
        {name: evaluation_returns(panel, windows, each, cost) for name, each in scores.items()}
        for cost in (BASE_COST, STRESS_COST)
    )
    permuted = np.array(
        [_permuted_sharpe(panel, windows, number, mapper) for number in range(1, PERMUTATIONS + 1)]
    )
    weeks = panel.weeks[windows[0].test_start :]
    gates = evaluate_gates(weeks, base, stress["EVO"], permuted)
    passed = all(gate.passed for gate in gates.values())
    return {
        "outcome": None if passed else Outcome.STOP_EVOLUTION.value,
        "gates": {
            name: {"passed": bool(gate.passed), "values": dict(gate.values)}
            for name, gate in gates.items()
        },
        "weeks": [str(week) for week in weeks],
        "contracts_per_week": panel.n_contracts[windows[0].test_start :].tolist(),
        "arms": {
            name: {"base_cost": _summary(base[name]), "stress_cost": _summary(stress[name])}
            for name in scores
        },
        "permuted_sharpes": permuted.tolist(),
        "formulas": _formula_rows(found),
        "learned_rules": _learned_rules(panel, windows),
    }


def _last_window_formulas(main_result: Mapping[str, object]) -> list[Formula]:
    rows = main_result["formulas"]
    last = max(row["window"] for row in rows)
    formulas = [tuple(row["tokens"]) for row in rows if row["window"] == last]
    if len(formulas) != len(START_VALUES):
        raise ValueError(f"expected {len(START_VALUES)} formulas, got {len(formulas)}")
    return formulas


def run_veto(main_result: Mapping[str, object], load_bars: Callable[[], DailyBars]) -> Result:
    """The single veto look; ``load_bars`` is only called when every gate passed (FR-020)."""
    gates = {
        name: Gate(gate["passed"], gate["values"]) for name, gate in main_result["gates"].items()
    }
    result: Result = {}

    def veto_mean() -> float:
        panel = build_panel(load_bars(), LAST_VETO_WEEK)
        veto = panel.slice(len(panel.weeks) - VETO_WEEKS, len(panel.weeks))
        returns = net_returns(veto, ensemble_scores(_last_window_formulas(main_result), veto))
        result["weeks"] = [str(week) for week in veto.weeks]
        result["contracts_per_week"] = veto.n_contracts.tolist()
        result["EVO"] = _summary(returns)
        return float(returns.mean())

    result["outcome"] = decide(gates, veto_mean).value
    return result
