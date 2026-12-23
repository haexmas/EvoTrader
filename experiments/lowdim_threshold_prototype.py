from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from evo_trader.data.loader import OHLCVDataset
from evo_trader.data.synthetic import generate_synthetic_forex_ohlcv
from evo_trader.engine.backtest import compute_open_to_open_returns
from evo_trader.features.technical import build_market_feature_matrix
from evo_trader.optimizers.cma_es import CustomCMAES


@dataclass(frozen=True)
class Thresholds:
    quiet_entry: float
    active_entry: float
    exit_score: float


def decode_thresholds(genes: np.ndarray, entry_cap: float = 0.60) -> Thresholds:
    """Map three unconstrained CMA genes to bounded, interpretable thresholds."""
    if genes.shape != (3,) or not bool(np.all(np.isfinite(genes))):
        raise ValueError("threshold genome must contain three finite values")
    if not math.isfinite(entry_cap) or entry_cap < 0.60 or entry_cap > 1.05:
        raise ValueError("entry cap must be in [0.60, 1.05]")
    bounded = 1.0 / (1.0 + np.exp(-np.clip(genes, -20.0, 20.0)))
    return Thresholds(
        quiet_entry=float(0.08 + (entry_cap - 0.08) * bounded[0]),
        active_entry=float(0.08 + (entry_cap - 0.08) * bounded[1]),
        exit_score=float(0.02 + 0.35 * bounded[2]),
    )


def fit_regularized_direction_core(
    features: np.ndarray,
    open_prices: np.ndarray,
    train_end: int,
    ridge_alpha: float = 10.0,
    direction_indices: tuple[int, ...] = (0, 2, 5),
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit a compact regularized direction core on next-open returns before train_end."""
    if features.ndim != 2 or features.shape[1] < 7:
        raise ValueError("feature matrix must have at least seven columns")
    if (
        len(open_prices) != len(features)
        or not (130 < train_end <= len(features) - 2)
        or ridge_alpha <= 0.0
    ):
        raise ValueError("training end or ridge regularization is invalid")
    indices = np.arange(128, train_end - 2)
    if (
        not direction_indices
        or min(direction_indices) < 0
        or max(direction_indices) >= features.shape[1]
    ):
        raise ValueError("direction feature indices are invalid")
    x = features[indices][:, direction_indices]
    y = compute_open_to_open_returns(open_prices)[indices]
    x_mean = np.mean(x, axis=0)
    y_mean = float(np.mean(y))
    centered_x = x - x_mean
    centered_y = y - y_mean
    gram = centered_x.T @ centered_x + ridge_alpha * np.eye(len(direction_indices))
    weights = np.linalg.solve(gram, centered_x.T @ centered_y)
    training_signal = centered_x @ weights
    signal_scale = max(float(np.std(training_signal)), 1e-8)
    return weights, x_mean, signal_scale


def build_direction_score(
    features: np.ndarray,
    direction_weights: np.ndarray,
    direction_center: np.ndarray,
    signal_scale: float,
    direction_indices: tuple[int, ...] = (0, 2, 5),
) -> np.ndarray:
    """Build the bounded direction score from the frozen Ridge direction core."""
    if (
        features.ndim != 2
        or features.shape[1] < 7
        or direction_weights.ndim != 1
        or direction_weights.shape != direction_center.shape
        or direction_weights.shape != (len(direction_indices),)
        or min(direction_indices, default=-1) < 0
        or max(direction_indices, default=features.shape[1]) >= features.shape[1]
    ):
        raise ValueError("features or direction weights have an invalid shape")
    if not math.isfinite(signal_scale) or signal_scale <= 0.0:
        raise ValueError("signal scale must be finite and positive")
    selected = features[:, direction_indices]
    return np.tanh(((selected - direction_center) @ direction_weights) / signal_scale)


def threshold_positions(
    score: np.ndarray,
    volatility_regime: np.ndarray,
    thresholds: Thresholds,
) -> np.ndarray:
    """Apply regime-specific entries and a score-based exit hysteresis."""
    if score.ndim != 1 or volatility_regime.shape != score.shape:
        raise ValueError("score and regime must be aligned one-dimensional arrays")
    positions = np.zeros(len(score), dtype=np.int8)
    position = 0
    for i, value in enumerate(score):
        if position == 0:
            entry = thresholds.active_entry if volatility_regime[i] > 0.0 else thresholds.quiet_entry
            if value >= entry:
                position = 1
            elif value <= -entry:
                position = -1
        elif position * value < thresholds.exit_score:
            position = 0
        positions[i] = position
    return positions


def evaluate_thresholds(
    genes: np.ndarray,
    features: np.ndarray,
    open_prices: np.ndarray,
    one_side_cost: np.ndarray,
    start: int,
    stop: int,
    direction_weights: np.ndarray,
    direction_center: np.ndarray,
    signal_scale: float,
    direction_indices: tuple[int, ...] = (0, 2, 5),
    entry_cap: float = 0.60,
) -> dict[str, float | int]:
    """Evaluate a synthetic segment with next-open returns and per-side costs."""
    if (
        len(open_prices) != len(features)
        or len(one_side_cost) != len(features)
        or not (0 <= start < stop <= len(features) - 2)
    ):
        raise ValueError("evaluation segment is outside the available bars")
    thresholds = decode_thresholds(genes, entry_cap)
    score = build_direction_score(
        features, direction_weights, direction_center, signal_scale, direction_indices
    )
    # Each scored segment begins flat so positions from feature warm-up do not
    # carry exposure into a window whose PnL has not been counted.
    held = threshold_positions(score[start:stop], features[start:stop, 6], thresholds)
    returns = compute_open_to_open_returns(open_prices)[start:stop]
    previous = np.concatenate((np.array([0], dtype=np.int8), held[:-1]))
    turnover = np.abs(held.astype(np.int16) - previous.astype(np.int16))
    costs = one_side_cost[start + 1 : stop + 1] * turnover
    net = held * returns - costs
    if held[-1] != 0:
        # Match the backtest engine's close_on_end fill at open[stop + 1].
        net[-1] -= one_side_cost[stop + 1] * abs(int(held[-1]))
        turnover[-1] += abs(int(held[-1]))
    equity = np.cumsum(net)
    peak = np.maximum.accumulate(np.maximum(0.0, equity))
    max_drawdown = float(np.max(peak - equity)) if len(equity) else 0.0
    entries = int(np.count_nonzero((previous == 0) & (held != 0)))
    gross = float(np.sum(held * returns))
    net_total = float(np.sum(net))
    return {
        "gross_return": gross,
        "net_return": net_total,
        "max_drawdown": max_drawdown,
        "entries": entries,
        "turnover": int(np.sum(turnover)),
        "bars": int(stop - start),
    }


def _fitness(
    genes: np.ndarray,
    features: np.ndarray,
    dataset: OHLCVDataset,
    train_end: int,
    direction_weights: np.ndarray,
    direction_center: np.ndarray,
    signal_scale: float,
    direction_indices: tuple[int, ...] = (0, 2, 5),
    cost_multiplier: float = 1.0,
    entry_cap: float = 0.60,
) -> float:
    if dataset.spread_cost is None:
        raise ValueError("synthetic dataset must include spread costs")
    if not math.isfinite(cost_multiplier) or cost_multiplier < 0.0:
        raise ValueError("cost multiplier must be finite and non-negative")
    # A decision at t uses the return from open[t+1] to open[t+2]. Keep both
    # opens inside the training slice [0, train_end); its last valid t is
    # train_end - 3, so evaluate_thresholds needs stop=train_end - 2.
    metrics = evaluate_thresholds(
        genes,
        features,
        dataset.open,
        cost_multiplier * (dataset.spread_cost + 0.00003),
        128,
        train_end - 2,
        direction_weights,
        direction_center,
        signal_scale,
        direction_indices,
        entry_cap,
    )
    return float(metrics["net_return"] - 0.75 * metrics["max_drawdown"])


def run_prototype(seed: int = 1701, generations: int = 20) -> dict[str, object]:
    """Fit on one generated path and report chronological and seed-held-out results."""
    if generations <= 0:
        raise ValueError("generations must be positive")
    training = generate_synthetic_forex_ohlcv(n_bars=3_200, seed=seed)
    if training.spread_cost is None:
        raise RuntimeError("synthetic Forex generator did not provide spread costs")
    training_features, _, _ = build_market_feature_matrix(
        training.timestamps, training.high, training.low, training.close, training.volume
    )
    split = 2_240
    direction_weights, direction_center, signal_scale = fit_regularized_direction_core(
        training_features, training.open, split
    )
    optimizer = CustomCMAES(
        x0=np.zeros(3, dtype=np.float64),
        sigma0=0.55,
        pop_size=20,
        param_scales=np.full(3, 0.8, dtype=np.float64),
        diagonal_gens=-1,
        seed=seed + 1,
    )
    best_genes = np.zeros(3, dtype=np.float64)
    best_fitness = -math.inf
    for _ in range(generations):
        population = optimizer.ask()
        fitness = np.array(
            [
                _fitness(
                    g,
                    training_features,
                    training,
                    split,
                    direction_weights,
                    direction_center,
                    signal_scale,
                )
                for g in population
            ],
            dtype=np.float64,
        )
        optimizer.tell(population, fitness)
        winner = int(np.argmax(fitness))
        if float(fitness[winner]) > best_fitness:
            best_fitness = float(fitness[winner])
            best_genes = population[winner].copy()

    thresholds = decode_thresholds(best_genes)
    fixed_genes = np.zeros(3, dtype=np.float64)
    fixed_thresholds = decode_thresholds(fixed_genes)
    fixed_metrics = evaluate_thresholds(
        fixed_genes,
        training_features,
        training.open,
        training.spread_cost + 0.00003,
        split,
        len(training.close) - 2,
        direction_weights,
        direction_center,
        signal_scale,
    )
    train_metrics = evaluate_thresholds(
        best_genes,
        training_features,
        training.open,
        training.spread_cost + 0.00003,
        split,
        len(training.close) - 2,
        direction_weights,
        direction_center,
        signal_scale,
    )
    held_out: list[dict[str, object]] = []
    for test_seed in (seed + 101, seed + 202, seed + 303):
        test = generate_synthetic_forex_ohlcv(n_bars=1_800, seed=test_seed)
        if test.spread_cost is None:
            raise RuntimeError("synthetic Forex generator did not provide spread costs")
        features, _, _ = build_market_feature_matrix(
            test.timestamps, test.high, test.low, test.close, test.volume
        )
        test_costs = test.spread_cost + 0.00003
        held_out.append({
            "seed": test_seed,
            "evolved": evaluate_thresholds(
                best_genes,
                features,
                test.open,
                test_costs,
                128,
                len(test.close) - 2,
                direction_weights,
                direction_center,
                signal_scale,
            ),
            "fixed": evaluate_thresholds(
                fixed_genes,
                features,
                test.open,
                test_costs,
                128,
                len(test.close) - 2,
                direction_weights,
                direction_center,
                signal_scale,
            ),
        })

    return {
        "experiment": "synthetic_lowdim_threshold_prototype",
        "data_scope": "generated synthetic FX-like paths only; no historical or holdout data",
        "return_unit": "cumulative log-return approximation after per-order spread and commission",
        "seed": seed,
        "generations": generations,
        "genome_parameters": 3,
        "direction_core": "three-feature ridge fit on training path, frozen before threshold evolution and evaluation",
        "direction_weights_x_1h_x_16h_x_ema_slope": direction_weights.tolist(),
        "direction_center_x_1h_x_16h_x_ema_slope": direction_center.tolist(),
        "direction_signal_scale": signal_scale,
        "evolved_thresholds": asdict(thresholds),
        "fixed_thresholds": asdict(fixed_thresholds),
        "training_fitness": best_fitness,
        "chronological_training_path_later_segment": train_metrics,
        "chronological_fixed_threshold_comparison": fixed_metrics,
        "independent_synthetic_seed_tests": held_out,
        "interpretation": (
            "engineering and overfit probe only; synthetic results do not estimate live or historical FX edge"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = run_prototype(args.seed, args.generations)
    rendered = json.dumps(result, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
