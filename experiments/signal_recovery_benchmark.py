from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from evo_trader.data.loader import OHLCVDataset
from evo_trader.engine.backtest import compute_open_to_open_returns
from evo_trader.features.technical import build_market_feature_matrix
from evo_trader.optimizers.cma_es import CustomCMAES
from experiments.lowdim_threshold_prototype import (
    _fitness,
    decode_thresholds,
    evaluate_thresholds,
    fit_regularized_direction_core,
)

SCENARIOS = ("trend", "mean_reversion", "volatility_gated", "null")
DIRECTION_INDICES = (0, 2, 4, 5)


@dataclass(frozen=True)
class RecoveryPath:
    dataset: OHLCVDataset
    features: np.ndarray
    active_regime: np.ndarray


def _generate_recovery_path(
    scenario: str,
    seed: int,
    n_bars: int = 1_600,
    signal_strength: float = 1.0,
) -> RecoveryPath:
    """Build a path whose return process has a known direction signal or no signal."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown recovery scenario: {scenario}")
    if n_bars < 300:
        raise ValueError("recovery path must contain at least 300 bars")
    if not math.isfinite(signal_strength) or signal_strength < 0.0:
        raise ValueError("signal strength must be finite and non-negative")

    rng = np.random.default_rng(seed)
    timestamps = 1_704_067_200 + np.arange(n_bars, dtype=np.int64) * 3_600
    open_prices = np.empty(n_bars, dtype=np.float64)
    high = np.empty(n_bars, dtype=np.float64)
    low = np.empty(n_bars, dtype=np.float64)
    close = np.empty(n_bars, dtype=np.float64)
    volume = np.empty(n_bars, dtype=np.float64)
    half_spread = np.full(n_bars, 0.000035, dtype=np.float64)
    returns = np.zeros(n_bars, dtype=np.float64)
    active_regime = np.ones(n_bars, dtype=bool)
    ema_log = math.log(1.085)
    ema_alpha = 2.0 / 51.0
    previous_close = 1.085

    for t in range(n_bars):
        active = scenario != "volatility_gated" or (t // 240) % 2 == 1
        active_regime[t] = active
        sigma = 0.00125 if active and scenario == "volatility_gated" else 0.00042
        if scenario != "volatility_gated":
            sigma = 0.00072

        open_prices[t] = previous_close
        if t > 0:
            recent_momentum = float(np.sum(returns[max(0, t - 8) : t]))
            distance = math.log(previous_close) - ema_log
            trend_direction = float(np.sign(recent_momentum))
            if scenario == "trend":
                drift = signal_strength * 0.00028 * trend_direction
            elif scenario == "mean_reversion":
                drift = -signal_strength * 0.00038 * float(np.sign(distance))
            elif scenario == "volatility_gated" and active:
                drift = signal_strength * 0.00034 * trend_direction
            else:
                drift = 0.0
            returns[t] = drift + sigma * rng.standard_normal()

        close[t] = open_prices[t] * math.exp(returns[t])
        wick = abs(rng.normal(0.0, sigma * 0.55))
        high[t] = max(open_prices[t], close[t]) * math.exp(wick)
        low[t] = min(open_prices[t], close[t]) * math.exp(-wick)
        volume[t] = math.exp(7.0 + rng.normal(0.0, 0.35))
        previous_close = close[t]
        ema_log += ema_alpha * (math.log(close[t]) - ema_log)

    dataset = OHLCVDataset(
        timestamps=timestamps,
        open=open_prices,
        high=high,
        low=low,
        close=close,
        volume=volume,
        spread_cost=half_spread,
        has_utc_timestamps=False,
        symbol=f"RECOVERY_{scenario.upper()}_{seed}",
    )
    dataset.validate()
    features, _, _ = build_market_feature_matrix(
        timestamps, high, low, close, volume, use_time_features=False
    )
    return RecoveryPath(dataset, features, active_regime)


def _correlation(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) < 3:
        return 0.0
    left_centered = left - np.mean(left)
    right_centered = right - np.mean(right)
    denom = float(np.linalg.norm(left_centered) * np.linalg.norm(right_centered))
    return float(left_centered @ right_centered / denom) if denom > 1e-15 else 0.0


def _direction_quality(
    score: np.ndarray, returns: np.ndarray, active_mask: np.ndarray
) -> dict[str, float]:
    valid = np.arange(128, len(score) - 2)
    target = returns[valid]
    predicted = score[valid]
    mask = active_mask[valid + 1]
    return {
        "pearson_all": _correlation(predicted, target),
        "sign_accuracy_all": float(np.mean(np.sign(predicted) == np.sign(target))),
        "pearson_active": _correlation(predicted[mask], target[mask]),
        "pearson_inactive": _correlation(predicted[~mask], target[~mask]),
    }


def _path_seeds(
    seed: int,
    scenario_index: int,
    train_index: int,
    test_index: int,
    train_seeds_per_scenario: int,
    test_seeds_per_model: int,
) -> tuple[int, int]:
    """Return unique training and test seeds for one model/test pair."""
    model_index = scenario_index * train_seeds_per_scenario + train_index
    model_count = len(SCENARIOS) * train_seeds_per_scenario
    train_seed = seed + model_index
    test_seed = seed + model_count + model_index * test_seeds_per_model + test_index
    return train_seed, test_seed


def run_signal_recovery_benchmark(
    seed: int = 27_001,
    generations: int = 12,
    train_seeds_per_scenario: int = 2,
    test_seeds_per_model: int = 5,
) -> dict[str, object]:
    """Compare a three-gene threshold policy across known-signal and null processes."""
    if generations <= 0 or train_seeds_per_scenario <= 0 or test_seeds_per_model <= 0:
        raise ValueError("generations and seed counts must be positive")
    if seed < 0:
        raise ValueError("seed must be non-negative")

    scenario_results: list[dict[str, object]] = []
    for scenario_index, scenario in enumerate(SCENARIOS):
        records: list[dict[str, object]] = []
        for train_index in range(train_seeds_per_scenario):
            train_seed, _ = _path_seeds(
                seed,
                scenario_index,
                train_index,
                0,
                train_seeds_per_scenario,
                test_seeds_per_model,
            )
            train = _generate_recovery_path(scenario, train_seed)
            train_end = 1_050
            direction_weights, direction_center, signal_scale = fit_regularized_direction_core(
                train.features,
                train.dataset.open,
                train_end,
                direction_indices=DIRECTION_INDICES,
            )
            optimizer = CustomCMAES(
                x0=np.zeros(3, dtype=np.float64),
                sigma0=0.55,
                pop_size=16,
                param_scales=np.full(3, 0.8, dtype=np.float64),
                diagonal_gens=-1,
                seed=train_seed + 1,
            )
            best_genes = np.zeros(3, dtype=np.float64)
            best_fitness = -math.inf
            for _ in range(generations):
                population = optimizer.ask()
                fitness = np.array(
                    [
                        _fitness(
                            genes,
                            train.features,
                            train.dataset,
                            train_end,
                            direction_weights,
                            direction_center,
                            signal_scale,
                            DIRECTION_INDICES,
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

            fixed_genes = np.zeros(3, dtype=np.float64)
            for test_index in range(test_seeds_per_model):
                _, test_seed = _path_seeds(
                    seed,
                    scenario_index,
                    train_index,
                    test_index,
                    train_seeds_per_scenario,
                    test_seeds_per_model,
                )
                test = _generate_recovery_path(scenario, test_seed)
                test_returns = compute_open_to_open_returns(test.dataset.open)
                test_scores = np.tanh(
                    (
                        test.features[:, DIRECTION_INDICES] - direction_center
                    )
                    @ direction_weights
                    / signal_scale
                )
                quality = _direction_quality(test_scores, test_returns, test.active_regime)
                cost = test.dataset.spread_cost + 0.00003
                evolved = evaluate_thresholds(
                    best_genes,
                    test.features,
                    test.dataset.open,
                    cost,
                    128,
                    len(test.dataset.close) - 2,
                    direction_weights,
                    direction_center,
                    signal_scale,
                    DIRECTION_INDICES,
                )
                fixed = evaluate_thresholds(
                    fixed_genes,
                    test.features,
                    test.dataset.open,
                    cost,
                    128,
                    len(test.dataset.close) - 2,
                    direction_weights,
                    direction_center,
                    signal_scale,
                    DIRECTION_INDICES,
                )
                records.append(
                    {
                        "train_seed": train_seed,
                        "test_seed": test_seed,
                        "best_train_fitness": best_fitness,
                        "thresholds": vars(decode_thresholds(best_genes)),
                        "direction_quality": quality,
                        "evolved": evolved,
                        "fixed": fixed,
                    }
                )

        scenario_results.append({"scenario": scenario, "records": records})

    return {
        "experiment": "known_signal_recovery_benchmark",
        "data_scope": "controlled generated paths only; no historical FX or holdout data",
        "scenarios": list(SCENARIOS),
        "signal_features": ["1h momentum", "16h momentum", "distance from EMA50", "EMA20 slope"],
        "direction_fit": "Ridge on each training path, frozen before CMA-ES and independent-seed tests",
        "evolved_parameters": 3,
        "generations": generations,
        "train_seeds_per_scenario": train_seeds_per_scenario,
        "test_seeds_per_model": test_seeds_per_model,
        "cost_model": "synthetic half-spread plus 0.3 bps commission per order",
        "return_unit": "cumulative log-return approximation (summed signed log returns minus relative costs)",
        "results": scenario_results,
        "interpretation": (
            "diagnostic only: known signal recovery and null behavior do not establish historical or live FX edge"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=27_001)
    parser.add_argument("--generations", type=int, default=12)
    parser.add_argument("--train-seeds", type=int, default=2)
    parser.add_argument("--test-seeds", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("experiments/signal_recovery_result.json"))
    args = parser.parse_args()
    result = run_signal_recovery_benchmark(
        args.seed, args.generations, args.train_seeds, args.test_seeds
    )
    rendered = json.dumps(result, indent=2, sort_keys=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
