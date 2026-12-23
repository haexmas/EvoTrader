from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from evo_trader.engine.backtest import compute_open_to_open_returns
from evo_trader.optimizers.cma_es import CustomCMAES
from experiments.lowdim_threshold_prototype import (
    build_direction_score,
    decode_thresholds,
    fit_regularized_direction_core,
    threshold_positions,
)
from experiments.signal_decay_abstention import (
    _derived_seed,
    _mean_t_interval,
    _sign_test_two_sided,
)
from experiments.signal_recovery_benchmark import DIRECTION_INDICES, _generate_recovery_path
from experiments.signal_crossfit_runtime_gate_reporting import (
    _holm_adjust,
    _median_iqr,
    _student_t_p_two_sided,
    render_report,
)

TRAIN_STRENGTHS = {"signal": 0.5, "null": 0.0}
TEST_CONDITIONS = {
    "stationary": ("signal", 0.5),
    "collapse": ("signal", 0.0),
    "null": ("null", 0.0),
}
FIT_MODES = ("in_sample", "chronological_oof")
GATE_MODES = ("off", "rolling_shadow_net_96")
COST_MULTIPLIERS = (1.0, 5.0)
ENTRY_CAP = 1.05
CALIBRATION_START = 682
TRAIN_END = 1_050
CALIBRATION_STOP = TRAIN_END - 2
RIDGE_OOF_END = 680
GATE_WINDOW = 96
T_CRITICAL_95_DF_29 = 2.045229642
PRIMARY_CONTRASTS = (
    {"name": "null_oof_minus_in_sample_C1_gate_off", "kind": "fit", "condition": "null", "cost": 1.0, "gate": "off"},
    {"name": "stationary_oof_minus_in_sample_C1_gate_off", "kind": "fit", "condition": "stationary", "cost": 1.0, "gate": "off"},
    {"name": "null_gate_on_minus_off_C1_oof", "kind": "gate", "condition": "null", "cost": 1.0, "fit": "chronological_oof"},
    {"name": "collapse_gate_on_minus_off_C1_oof", "kind": "gate", "condition": "collapse", "cost": 1.0, "fit": "chronological_oof"},
)


def _net_metrics(
    held: np.ndarray,
    returns: np.ndarray,
    one_side_cost: np.ndarray,
    start: int,
    stop: int,
) -> dict[str, float | int]:
    previous = np.concatenate((np.array([0], dtype=np.int8), held[:-1]))
    turnover = np.abs(held.astype(np.int16) - previous.astype(np.int16))
    costs = one_side_cost[start + 1 : stop + 1] * turnover
    net = held * returns[start:stop] - costs
    if len(held) and held[-1] != 0:
        net[-1] -= one_side_cost[stop + 1] * abs(int(held[-1]))
        turnover[-1] += abs(int(held[-1]))
    equity = np.cumsum(net)
    peak = np.maximum.accumulate(np.maximum(0.0, equity))
    drawdown = float(np.max(peak - equity)) if len(equity) else 0.0
    return {
        "net_return": float(np.sum(net)),
        "gross_return": float(np.sum(held * returns[start:stop])),
        "max_drawdown": drawdown,
        "turnover": int(np.sum(turnover)),
        "entries": int(np.count_nonzero((previous == 0) & (held != 0))),
    }


def _positions_with_gate(
    score: np.ndarray,
    regime: np.ndarray,
    returns: np.ndarray,
    one_side_cost: np.ndarray,
    thresholds: Any,
    start: int,
    stop: int,
    gate_window: int = GATE_WINDOW,
) -> tuple[np.ndarray, np.ndarray]:
    base = threshold_positions(score[start:stop], regime[start:stop], thresholds)
    base_previous = np.concatenate((np.array([0], dtype=np.int8), base[:-1]))
    base_turnover = np.abs(base.astype(np.int16) - base_previous.astype(np.int16))
    base_cost = one_side_cost[start + 1 : stop + 1] * base_turnover
    shadow_net = base * returns[start:stop] - base_cost
    cumulative = np.concatenate((np.array([0.0]), np.cumsum(shadow_net)))

    gated = np.zeros_like(base)
    gate_on = np.ones(len(base), dtype=bool)
    for local_index in range(len(base)):
        # At decision t, returns from decisions t-1 and t are not fully known.
        completed_stop = max(0, local_index - 1)
        completed_start = max(0, completed_stop - gate_window)
        if completed_stop - completed_start == gate_window:
            rolling_net = cumulative[completed_stop] - cumulative[completed_start]
            gate_on[local_index] = float(rolling_net) > 0.0
        if gate_on[local_index]:
            gated[local_index] = base[local_index]
    return gated, gate_on


def evaluate_with_runtime_gate(
    genes: np.ndarray,
    features: np.ndarray,
    returns: np.ndarray,
    one_side_cost: np.ndarray,
    start: int,
    stop: int,
    weights: np.ndarray,
    center: np.ndarray,
    signal_scale: float,
    gate_enabled: bool,
) -> dict[str, float | int]:
    thresholds = decode_thresholds(genes, ENTRY_CAP)
    score = build_direction_score(
        features, weights, center, signal_scale, DIRECTION_INDICES
    )
    if gate_enabled:
        held, gate_on = _positions_with_gate(
            score,
            features[:, 6],
            returns,
            one_side_cost,
            thresholds,
            start,
            stop,
        )
    else:
        held = threshold_positions(score[start:stop], features[start:stop, 6], thresholds)
        gate_on = np.ones(len(held), dtype=bool)
    result = _net_metrics(held, returns, one_side_cost, start, stop)
    result["gate_on_fraction"] = float(np.mean(gate_on)) if len(gate_on) else 1.0
    return result


def _fitness_on_calibration(
    genes: np.ndarray,
    features: np.ndarray,
    dataset: Any,
    returns: np.ndarray,
    weights: np.ndarray,
    center: np.ndarray,
    signal_scale: float,
    cost: float,
    gate_enabled: bool,
) -> float:
    if dataset.spread_cost is None:
        raise ValueError("synthetic dataset must include spread costs")
    metrics = evaluate_with_runtime_gate(
        genes,
        features,
        returns,
        cost * (dataset.spread_cost + 0.00003),
        CALIBRATION_START,
        CALIBRATION_STOP,
        weights,
        center,
        signal_scale,
        gate_enabled,
    )
    return float(metrics["net_return"] - 0.75 * metrics["max_drawdown"])


def _evolve_thresholds(
    features: np.ndarray,
    dataset: Any,
    returns: np.ndarray,
    weights: np.ndarray,
    center: np.ndarray,
    signal_scale: float,
    cost: float,
    gate_enabled: bool,
    seed: int,
    generations: int,
    population: int,
) -> tuple[np.ndarray, float]:
    optimizer = CustomCMAES(
        x0=np.zeros(3, dtype=np.float64),
        sigma0=0.55,
        pop_size=population,
        param_scales=np.full(3, 0.8, dtype=np.float64),
        diagonal_gens=-1,
        seed=seed,
    )
    best_genes = np.zeros(3, dtype=np.float64)
    best_fitness = -math.inf
    for _ in range(generations):
        candidates = optimizer.ask()
        fitness = np.asarray(
            [
                _fitness_on_calibration(
                    genes,
                    features,
                    dataset,
                    returns,
                    weights,
                    center,
                    signal_scale,
                    cost,
                    gate_enabled,
                )
                for genes in candidates
            ],
            dtype=np.float64,
        )
        optimizer.tell(candidates, fitness)
        winner = int(np.argmax(fitness))
        if float(fitness[winner]) > best_fitness:
            best_fitness = float(fitness[winner])
            best_genes = candidates[winner].copy()
    return best_genes, best_fitness


def _assert_gate_causal() -> None:
    rng = np.random.default_rng(42)
    score = np.tanh(rng.normal(size=300))
    regime = np.ones(300)
    returns = rng.normal(0.0, 0.001, size=300)
    costs = np.full(300, 0.00005)
    thresholds = decode_thresholds(np.zeros(3), ENTRY_CAP)
    original, _ = _positions_with_gate(score, regime, returns, costs, thresholds, 0, 298)
    changed_returns = returns.copy()
    changed_returns[150:] += 0.1
    changed, _ = _positions_with_gate(
        score, regime, changed_returns, costs, thresholds, 0, 298
    )
    if not np.array_equal(original[:152], changed[:152]):
        raise RuntimeError("runtime gate causality preflight failed")


def run_signal_crossfit_runtime_gate(
    seed: int = 72_023,
    generations: int = 12,
    clusters: int = 30,
    test_paths_per_cluster: int = 20,
    population: int = 16,
    n_bars: int = 1_600,
) -> dict[str, Any]:
    if clusters != 30:
        raise ValueError("the frozen t intervals require exactly 30 clusters")
    if min(generations, test_paths_per_cluster, population) <= 0:
        raise ValueError("generation, path, and population counts must be positive")
    _assert_gate_causal()

    records: dict[tuple[str, float, str, str], list[dict[str, Any]]] = {}
    for condition in TEST_CONDITIONS:
        for cost in COST_MULTIPLIERS:
            for fit_mode in FIT_MODES:
                for gate_mode in GATE_MODES:
                    records[(condition, cost, fit_mode, gate_mode)] = []

    for train_group, train_strength in TRAIN_STRENGTHS.items():
        conditions = [
            name for name, (group, _) in TEST_CONDITIONS.items() if group == train_group
        ]
        for cluster in range(clusters):
            model_index = (0 if train_group == "signal" else clusters) + cluster
            train_seed = _derived_seed(seed, 11, model_index)
            training = _generate_recovery_path("trend", train_seed, n_bars, train_strength)
            train_returns = compute_open_to_open_returns(training.dataset.open)
            for fit_mode in FIT_MODES:
                ridge_end = TRAIN_END if fit_mode == "in_sample" else RIDGE_OOF_END
                weights, center, signal_scale = fit_regularized_direction_core(
                    training.features,
                    training.dataset.open,
                    ridge_end,
                    direction_indices=DIRECTION_INDICES,
                )
                for cost in COST_MULTIPLIERS:
                    for gate_mode in GATE_MODES:
                        optimizer_seed = _derived_seed(seed, 13, model_index)
                        genes, best_fitness = _evolve_thresholds(
                            training.features,
                            training.dataset,
                            train_returns,
                            weights,
                            center,
                            signal_scale,
                            cost,
                            gate_mode != "off",
                            optimizer_seed,
                            generations,
                            population,
                        )
                        for condition in conditions:
                            _, test_strength = TEST_CONDITIONS[condition]
                            test_net: list[float] = []
                            test_turnover: list[float] = []
                            test_gate_fraction: list[float] = []
                            for test_index in range(test_paths_per_cluster):
                                test_seed = _derived_seed(seed, 12, model_index, test_index)
                                test_path = _generate_recovery_path(
                                    "trend", test_seed, n_bars, test_strength
                                )
                                test_returns = compute_open_to_open_returns(test_path.dataset.open)
                                metrics = evaluate_with_runtime_gate(
                                    genes,
                                    test_path.features,
                                    test_returns,
                                    cost * (test_path.dataset.spread_cost + 0.00003),
                                    128,
                                    n_bars - 2,
                                    weights,
                                    center,
                                    signal_scale,
                                    gate_mode != "off",
                                )
                                test_net.append(float(metrics["net_return"]))
                                test_turnover.append(float(metrics["turnover"]))
                                test_gate_fraction.append(float(metrics["gate_on_fraction"]))
                            records[(condition, cost, fit_mode, gate_mode)].append(
                                {
                                    "cluster": cluster,
                                    "train_seed": train_seed,
                                    "best_train_fitness": best_fitness,
                                    "thresholds": vars(decode_thresholds(genes, ENTRY_CAP)),
                                    "mean_net": float(np.mean(test_net)),
                                    "mean_turnover": float(np.mean(test_turnover)),
                                    "mean_gate_on_fraction": float(np.mean(test_gate_fraction)),
                                    "test_net": test_net,
                                }
                            )

    cells = []
    cell_lookup: dict[tuple[str, float, str, str], dict[str, Any]] = {}
    for key, clusters_data in records.items():
        condition, cost, fit_mode, gate_mode = key
        cell = {
            "condition": condition,
            "cost_multiplier": cost,
            "fit_mode": fit_mode,
            "gate_mode": gate_mode,
            "mean_net": float(np.mean([item["mean_net"] for item in clusters_data])),
            "mean_turnover": float(np.mean([item["mean_turnover"] for item in clusters_data])),
            "mean_gate_on_fraction": float(
                np.mean([item["mean_gate_on_fraction"] for item in clusters_data])
            ),
            "clusters": clusters_data,
        }
        cells.append(cell)
        cell_lookup[key] = cell

    contrasts = []
    for spec in PRIMARY_CONTRASTS:
        condition = spec["condition"]
        cost = spec["cost"]
        if spec["kind"] == "fit":
            left = cell_lookup[(condition, cost, "chronological_oof", "off")]
            right = cell_lookup[(condition, cost, "in_sample", "off")]
        else:
            left = cell_lookup[(condition, cost, "chronological_oof", "rolling_shadow_net_96")]
            right = cell_lookup[(condition, cost, "chronological_oof", "off")]
        deltas = [
            float(a["mean_net"]) - float(b["mean_net"])
            for a, b in zip(left["clusters"], right["clusters"], strict=True)
        ]
        median, iqr = _median_iqr(deltas)
        contrasts.append(
            {
                "name": spec["name"],
                "condition": condition,
                "cost_multiplier": cost,
                "left_minus_right": "OOF minus in-sample" if spec["kind"] == "fit" else "gate on minus off",
                "mean_paired_delta": float(np.mean(deltas)),
                "t_ci95": _mean_t_interval(deltas),
                "median_paired_delta": median,
                "iqr_paired_delta": iqr,
                "raw_t_p": _student_t_p_two_sided(deltas),
                "sign_test_p": _sign_test_two_sided(deltas),
                "positive_clusters": sum(value > 0.0 for value in deltas),
                "cluster_deltas": deltas,
            }
        )
    _holm_adjust(contrasts)

    return {
        "experiment": "signal_crossfit_runtime_gate",
        "seed": seed,
        "data_scope": "controlled synthetic paths only; no historical FX or holdout data",
        "protocol": {
            "conditions": {
                key: {"train_group": value[0], "test_strength": value[1]}
                for key, value in TEST_CONDITIONS.items()
            },
            "cost_multipliers": list(COST_MULTIPLIERS),
            "clusters": clusters,
            "test_paths_per_cluster": test_paths_per_cluster,
            "generations": generations,
            "population": population,
            "entry_cap": ENTRY_CAP,
            "ridge_in_sample_train_end": TRAIN_END,
            "ridge_oof_train_end": RIDGE_OOF_END,
            "threshold_calibration_indices": [CALIBRATION_START, CALIBRATION_STOP],
            "purge_decision_indices": [RIDGE_OOF_END, CALIBRATION_START],
            "runtime_gate": "rolling 96 completed shadow-policy per-bar net returns; active after warm-up iff rolling sum > 0; causal lag through decision t-2",
            "rng": "SeedSequence-separated training, test, and optimizer domains; common seeds across paired arms",
            "primary_contrasts": [spec["name"] for spec in PRIMARY_CONTRASTS],
            "inference": "paired cluster-mean Student-t 95% intervals and paired t tests; Holm-adjusted across four primary contrasts; sign test and median/IQR secondary",
            "scope_limit": "low-dimensional evaluator with constant synthetic costs; production fx_costs.py/backtest.py bridge deferred",
        },
        "gate_causality_preflight": "passed: modifying returns from index 150 does not alter gated positions through index 151",
        "cells": cells,
        "primary_contrasts": contrasts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=72_023)
    parser.add_argument("--out-json", type=Path, default=Path("experiments/signal_crossfit_runtime_gate_result.json"))
    parser.add_argument("--out-report", type=Path, default=Path("experiments/signal_crossfit_runtime_gate_report.md"))
    args = parser.parse_args()
    result = run_signal_crossfit_runtime_gate(seed=args.seed)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.out_report.write_text(render_report(result), encoding="utf-8")
    print(render_report(result))


if __name__ == "__main__":
    main()
