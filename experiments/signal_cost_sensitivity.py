from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np

from evo_trader.engine.backtest import compute_open_to_open_returns
from evo_trader.optimizers.cma_es import CustomCMAES
from experiments.lowdim_threshold_prototype import (
    _fitness,
    build_direction_score,
    decode_thresholds,
    evaluate_thresholds,
    fit_regularized_direction_core,
)
from experiments.signal_recovery_benchmark import (
    DIRECTION_INDICES,
    RecoveryPath,
    SCENARIOS,
    _direction_quality,
    _generate_recovery_path,
)

SIGNAL_STRENGTHS = (0.0, 0.5, 1.0, 2.0)
COST_MULTIPLIERS = (0.0, 1.0, 5.0)
SIGNAL_SCENARIOS = ("trend", "mean_reversion", "volatility_gated")


def _bootstrap_interval(values: Sequence[float], seed: int, resamples: int = 2_000) -> list[float]:
    """Percentile interval resampling independent training-seed cluster means."""
    sample = np.asarray(values, dtype=np.float64)
    if sample.ndim != 1 or len(sample) == 0:
        raise ValueError("bootstrap values must be a non-empty vector")
    mean = float(np.mean(sample))
    if len(sample) == 1:
        return [mean, mean]
    rng = np.random.default_rng(seed)
    draws = rng.choice(sample, size=(resamples, len(sample)), replace=True).mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return [float(low), float(high)]


def _path_seeds(
    seed: int,
    scenario_index: int,
    train_index: int,
    test_index: int,
    train_seed_count: int,
    test_seed_count: int,
) -> tuple[int, int]:
    """Use common random numbers across strengths and costs, unique across clusters."""
    train_seed = seed + scenario_index * train_seed_count + train_index
    model_index = scenario_index * train_seed_count + train_index
    test_seed = seed + 1_000_000 + model_index * test_seed_count + test_index
    return train_seed, test_seed


def _evolve_thresholds(
    train_path: RecoveryPath,
    train_end: int,
    direction_weights: np.ndarray,
    direction_center: np.ndarray,
    signal_scale: float,
    cost_multiplier: float,
    seed: int,
    generations: int,
    pop_size: int,
) -> tuple[np.ndarray, float]:
    optimizer = CustomCMAES(
        x0=np.zeros(3, dtype=np.float64),
        sigma0=0.55,
        pop_size=pop_size,
        param_scales=np.full(3, 0.8, dtype=np.float64),
        diagonal_gens=-1,
        seed=seed,
    )
    best_genes = np.zeros(3, dtype=np.float64)
    best_fitness = -math.inf
    for _ in range(generations):
        population = optimizer.ask()
        fitness = np.array(
            [
                _fitness(
                    genes,
                    train_path.features,
                    train_path.dataset,
                    train_end,
                    direction_weights,
                    direction_center,
                    signal_scale,
                    DIRECTION_INDICES,
                    cost_multiplier,
                )
                for genes in population
            ],
            dtype=np.float64,
        )
        optimizer.tell(population, fitness)
        winner = int(np.argmax(fitness))
        if float(fitness[winner]) > best_fitness:
            best_fitness = float(fitness[winner])
            best_genes = population[winner].copy()
    return best_genes, best_fitness


def _summarize_cell(
    scenario: str,
    signal_strength: float,
    cost_multiplier: float,
    train_clusters: list[dict[str, object]],
    bootstrap_seed: int,
) -> dict[str, object]:
    def values(metric: str) -> list[float]:
        return [float(cluster[metric]) for cluster in train_clusters]

    evolved = values("mean_evolved_net")
    fixed = values("mean_fixed_net")
    delta = values("mean_delta_net")
    summary: dict[str, object] = {
        "scenario": scenario,
        "signal_strength": signal_strength,
        "cost_multiplier": cost_multiplier,
        "training_clusters": len(train_clusters),
        "test_paths_per_cluster": len(train_clusters[0]["test_evolved_net"]),
        "mean_evolved_net": float(np.mean(evolved)),
        "mean_evolved_net_ci95": _bootstrap_interval(evolved, bootstrap_seed),
        "mean_fixed_net": float(np.mean(fixed)),
        "mean_fixed_net_ci95": _bootstrap_interval(fixed, bootstrap_seed + 1),
        "mean_paired_delta_net": float(np.mean(delta)),
        "mean_paired_delta_net_ci95": _bootstrap_interval(delta, bootstrap_seed + 2),
        "threshold_win_clusters": int(sum(value > 0.0 for value in delta)),
        "positive_evolved_clusters": int(sum(value > 0.0 for value in evolved)),
        "mean_evolved_turnover": float(np.mean(values("mean_evolved_turnover"))),
        "mean_fixed_turnover": float(np.mean(values("mean_fixed_turnover"))),
        "mean_direction_pearson": float(np.mean(values("mean_direction_pearson"))),
        "direction_pearson_ci95": _bootstrap_interval(
            values("mean_direction_pearson"), bootstrap_seed + 3
        ),
        "train_clusters": train_clusters,
    }
    if scenario == "volatility_gated":
        active = values("mean_active_pearson")
        inactive = values("mean_inactive_pearson")
        active_delta = [a - i for a, i in zip(active, inactive, strict=True)]
        summary.update(
            {
                "mean_active_pearson": float(np.mean(active)),
                "mean_inactive_pearson": float(np.mean(inactive)),
                "active_minus_inactive_ci95": _bootstrap_interval(
                    active_delta, bootstrap_seed + 4
                ),
            }
        )
    if scenario == "null":
        false_positives = sum(
            float(cluster["evolved_test_net_ci95_low"]) > 0.0 for cluster in train_clusters
        )
        summary["models_with_positive_test_ci"] = int(false_positives)
        summary["estimated_positive_ci_fraction"] = false_positives / len(train_clusters)
    return summary


def run_signal_cost_sensitivity(
    seed: int = 31_001,
    generations: int = 12,
    train_seed_count: int = 20,
    test_seed_count: int = 20,
    pop_size: int = 16,
    signal_strengths: Sequence[float] = SIGNAL_STRENGTHS,
    cost_multipliers: Sequence[float] = COST_MULTIPLIERS,
    scenarios: Sequence[str] = (*SIGNAL_SCENARIOS, "null"),
    n_bars: int = 1_600,
    train_end: int = 1_050,
) -> dict[str, object]:
    """Run paired signal-amplitude/cost cells with seed-cluster bootstrap summaries."""
    if min(generations, train_seed_count, test_seed_count, pop_size) <= 0:
        raise ValueError("generations, seed counts, and population size must be positive")
    if seed < 0 or not (130 < train_end <= n_bars - 2):
        raise ValueError("seed or train/test boundary is invalid")
    if not signal_strengths or any(not math.isfinite(s) or s < 0.0 for s in signal_strengths):
        raise ValueError("signal strengths must be finite and non-negative")
    if not cost_multipliers or any(not math.isfinite(c) or c < 0.0 for c in cost_multipliers):
        raise ValueError("cost multipliers must be finite and non-negative")
    if not scenarios or any(scenario not in (*SIGNAL_SCENARIOS, "null") for scenario in scenarios):
        raise ValueError("unknown sensitivity scenario")

    cells: list[dict[str, object]] = []
    config_index = 0
    for scenario_index, scenario in enumerate(scenarios):
        levels = (0.0,) if scenario == "null" else tuple(float(s) for s in signal_strengths)
        for signal_strength in levels:
            for cost_multiplier in cost_multipliers:
                clusters: list[dict[str, object]] = []
                for train_index in range(train_seed_count):
                    train_seed, _ = _path_seeds(
                        seed,
                        scenario_index,
                        train_index,
                        0,
                        train_seed_count,
                        test_seed_count,
                    )
                    train_path = _generate_recovery_path(
                        scenario, train_seed, n_bars, signal_strength
                    )
                    direction_weights, direction_center, signal_scale = (
                        fit_regularized_direction_core(
                            train_path.features,
                            train_path.dataset.open,
                            train_end,
                            direction_indices=DIRECTION_INDICES,
                        )
                    )
                    genes, best_fitness = _evolve_thresholds(
                        train_path,
                        train_end,
                        direction_weights,
                        direction_center,
                        signal_scale,
                        cost_multiplier,
                        train_seed + 1,
                        generations,
                        pop_size,
                    )
                    fixed_genes = np.zeros(3, dtype=np.float64)
                    test_net_evolved: list[float] = []
                    test_net_fixed: list[float] = []
                    test_turnover_evolved: list[float] = []
                    test_turnover_fixed: list[float] = []
                    test_direction_corr: list[float] = []
                    test_active_corr: list[float] = []
                    test_inactive_corr: list[float] = []
                    for test_index in range(test_seed_count):
                        _, test_seed = _path_seeds(
                            seed,
                            scenario_index,
                            train_index,
                            test_index,
                            train_seed_count,
                            test_seed_count,
                        )
                        test_path = _generate_recovery_path(
                            scenario, test_seed, n_bars, signal_strength
                        )
                        test_path.dataset.validate()
                        if test_path.dataset.spread_cost is None:
                            raise RuntimeError("recovery generator did not provide spread costs")
                        cost = cost_multiplier * (test_path.dataset.spread_cost + 0.00003)
                        score = build_direction_score(
                            test_path.features,
                            direction_weights,
                            direction_center,
                            signal_scale,
                            DIRECTION_INDICES,
                        )
                        quality = _direction_quality(
                            score,
                            compute_open_to_open_returns(test_path.dataset.open),
                            test_path.active_regime,
                        )
                        evolved = evaluate_thresholds(
                            genes,
                            test_path.features,
                            test_path.dataset.open,
                            cost,
                            128,
                            n_bars - 2,
                            direction_weights,
                            direction_center,
                            signal_scale,
                            DIRECTION_INDICES,
                        )
                        fixed = evaluate_thresholds(
                            fixed_genes,
                            test_path.features,
                            test_path.dataset.open,
                            cost,
                            128,
                            n_bars - 2,
                            direction_weights,
                            direction_center,
                            signal_scale,
                            DIRECTION_INDICES,
                        )
                        test_net_evolved.append(float(evolved["net_return"]))
                        test_net_fixed.append(float(fixed["net_return"]))
                        test_turnover_evolved.append(float(evolved["turnover"]))
                        test_turnover_fixed.append(float(fixed["turnover"]))
                        test_direction_corr.append(quality["pearson_all"])
                        test_active_corr.append(quality["pearson_active"])
                        test_inactive_corr.append(quality["pearson_inactive"])

                    evolved_test_ci = _bootstrap_interval(
                        test_net_evolved,
                        train_seed + test_seed_count + config_index,
                        resamples=2_000,
                    )
                    clusters.append(
                        {
                            "train_seed": train_seed,
                            "best_train_fitness": best_fitness,
                            "thresholds": vars(decode_thresholds(genes)),
                            "mean_evolved_net": float(np.mean(test_net_evolved)),
                            "evolved_test_net_ci95_low": evolved_test_ci[0],
                            "mean_fixed_net": float(np.mean(test_net_fixed)),
                            "mean_delta_net": float(np.mean(np.asarray(test_net_evolved) - test_net_fixed)),
                            "mean_evolved_turnover": float(np.mean(test_turnover_evolved)),
                            "mean_fixed_turnover": float(np.mean(test_turnover_fixed)),
                            "mean_direction_pearson": float(np.mean(test_direction_corr)),
                            "mean_active_pearson": float(np.mean(test_active_corr)),
                            "mean_inactive_pearson": float(np.mean(test_inactive_corr)),
                            "test_evolved_net": test_net_evolved,
                            "test_fixed_net": test_net_fixed,
                        }
                    )
                cells.append(
                    _summarize_cell(
                        scenario,
                        signal_strength,
                        float(cost_multiplier),
                        clusters,
                        seed + config_index * 10_007,
                    )
                )
                config_index += 1

    return {
        "experiment": "signal_strength_cost_sensitivity",
        "seed": seed,
        "data_scope": "controlled synthetic paths only; no historical FX or holdout data",
        "signal_strengths": list(signal_strengths),
        "cost_multipliers": list(cost_multipliers),
        "scenarios": list(scenarios),
        "train_seed_count": train_seed_count,
        "test_seed_count_per_model": test_seed_count,
        "cma_generations": generations,
        "cma_population": pop_size,
        "n_bars_per_path": n_bars,
        "train_end_exclusive": train_end,
        "direction_features": list(DIRECTION_INDICES),
        "ridge_alpha": 10.0,
        "seed_handling": "common random numbers across signal strengths and costs; test seeds nested by training seed",
        "primary_unit": "training-seed cluster mean over independent test paths",
        "intervals": "deterministic 95% percentile bootstrap over training-seed cluster means; descriptive, no bar-level p-values",
        "signal_strength_definition": "multiplies deterministic drift only; noise variance is held fixed within each scenario",
        "cost_definition": "multiplies half-spread and per-order commission together; C=0 is frictionless",
        "cells": cells,
        "interpretation": (
            "engineering sensitivity and false-positive diagnostic only; not a historical or live FX performance estimate"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=31_001)
    parser.add_argument("--generations", type=int, default=12)
    parser.add_argument("--train-seeds", type=int, default=20)
    parser.add_argument("--test-seeds", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("experiments/signal_cost_sensitivity_result.json"))
    args = parser.parse_args()
    result = run_signal_cost_sensitivity(
        seed=args.seed,
        generations=args.generations,
        train_seed_count=args.train_seeds,
        test_seed_count=args.test_seeds,
    )
    rendered = json.dumps(result, indent=2, sort_keys=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
