from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from evo_trader.optimizers.cma_es import CustomCMAES
from experiments.lowdim_threshold_prototype import (
    _fitness,
    decode_thresholds,
    evaluate_thresholds,
    fit_regularized_direction_core,
)
from experiments.signal_recovery_benchmark import (
    DIRECTION_INDICES,
    _generate_recovery_path,
)

TRAIN_STRENGTHS = {"signal": 0.5, "null": 0.0}
TEST_CONDITIONS = {
    "stationary": ("signal", 0.5),
    "decay": ("signal", 0.15),
    "collapse": ("signal", 0.0),
    "null": ("null", 0.0),
}
COST_MULTIPLIERS = (0.0, 1.0, 5.0)
ENTRY_CAPS = {
    "current_cap": 0.60,
    "wider_active_cap": 0.99,
    "abstention_cap": 1.05,
}
PRIMARY_CONTRASTS = (
    ("decay", 1.0),
    ("decay", 5.0),
    ("collapse", 1.0),
    ("collapse", 5.0),
    ("stationary", 1.0),
    ("null", 1.0),
)
T_CRITICAL_95_DF_29 = 2.045229642


def _derived_seed(root_seed: int, domain: int, *indices: int) -> int:
    """Derive a deterministic seed from disjoint path/optimizer namespaces."""
    words = [root_seed, domain, *indices]
    return int(np.random.SeedSequence(words).generate_state(1, dtype=np.uint32)[0])


def _evolve_thresholds(
    features: np.ndarray,
    dataset: Any,
    train_end: int,
    weights: np.ndarray,
    center: np.ndarray,
    signal_scale: float,
    cost_multiplier: float,
    entry_cap: float,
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
        scores = np.array(
            [
                _fitness(
                    genes,
                    features,
                    dataset,
                    train_end,
                    weights,
                    center,
                    signal_scale,
                    DIRECTION_INDICES,
                    cost_multiplier,
                    entry_cap,
                )
                for genes in population
            ],
            dtype=np.float64,
        )
        optimizer.tell(population, scores)
        winner = int(np.argmax(scores))
        if float(scores[winner]) > best_fitness:
            best_fitness = float(scores[winner])
            best_genes = population[winner].copy()
    return best_genes, best_fitness


def _evaluate_cluster(
    features: np.ndarray,
    dataset: Any,
    weights: np.ndarray,
    center: np.ndarray,
    signal_scale: float,
    genes: np.ndarray,
    cost_multiplier: float,
    entry_cap: float,
) -> dict[str, float | int]:
    if dataset.spread_cost is None:
        raise RuntimeError("recovery path has no synthetic spread")
    cost = cost_multiplier * (dataset.spread_cost + 0.00003)
    return evaluate_thresholds(
        genes,
        features,
        dataset.open,
        cost,
        128,
        len(dataset.close) - 2,
        weights,
        center,
        signal_scale,
        DIRECTION_INDICES,
        entry_cap,
    )


def _sign_test_two_sided(values: list[float]) -> float:
    nonzero = [value for value in values if value != 0.0]
    n = len(nonzero)
    if n == 0:
        return 1.0
    wins = sum(value > 0.0 for value in nonzero)
    tail = min(wins, n - wins)
    one_tail = sum(math.comb(n, k) for k in range(tail + 1)) / (2**n)
    return min(1.0, 2.0 * one_tail)


def _mean_t_interval(values: list[float]) -> list[float]:
    sample = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(sample))
    half_width = T_CRITICAL_95_DF_29 * float(np.std(sample, ddof=1)) / math.sqrt(len(sample))
    return [mean - half_width, mean + half_width]


def _summarize(
    condition: str,
    cost_multiplier: float,
    capped: list[dict[str, Any]],
    wider: list[dict[str, Any]],
    open_cap: list[dict[str, Any]],
) -> dict[str, Any]:
    current_to_abstention = [
        float(high["mean_net"]) - float(low["mean_net"])
        for low, high in zip(capped, open_cap, strict=True)
    ]
    abstention_minus_wider = [
        float(high["mean_net"]) - float(mid["mean_net"])
        for mid, high in zip(wider, open_cap, strict=True)
    ]
    return {
        "condition": condition,
        "cost_multiplier": cost_multiplier,
        "training_clusters": len(current_to_abstention),
        "test_paths_per_cluster": len(capped[0]["test_net"]),
        "mean_net_current_cap": float(np.mean([x["mean_net"] for x in capped])),
        "mean_net_wider_active_cap": float(np.mean([x["mean_net"] for x in wider])),
        "mean_net_abstention_cap": float(np.mean([x["mean_net"] for x in open_cap])),
        "mean_delta_abstention_minus_current": float(np.mean(current_to_abstention)),
        "mean_delta_abstention_minus_wider": float(np.mean(abstention_minus_wider)),
        "abstention_minus_wider_t_ci95": _mean_t_interval(abstention_minus_wider),
        "abstention_minus_wider_sign_test_p": _sign_test_two_sided(abstention_minus_wider),
        "positive_abstention_minus_wider_clusters": sum(
            value > 0.0 for value in abstention_minus_wider
        ),
        "abstention_minus_current_t_ci95": _mean_t_interval(current_to_abstention),
        "current_cap_mean_turnover": float(np.mean([x["mean_turnover"] for x in capped])),
        "wider_active_cap_mean_turnover": float(np.mean([x["mean_turnover"] for x in wider])),
        "abstention_cap_mean_turnover": float(np.mean([x["mean_turnover"] for x in open_cap])),
        "abstention_cap_flat_models": sum(x["mean_turnover"] == 0.0 for x in open_cap),
        "clusters": [
            {
                "train_index": index,
                "current_cap_mean_net": float(low["mean_net"]),
                "wider_active_cap_mean_net": float(mid["mean_net"]),
                "abstention_cap_mean_net": float(high["mean_net"]),
                "abstention_minus_current": current_to_abstention[index],
                "abstention_minus_wider": abstention_minus_wider[index],
                "current_cap_mean_turnover": float(low["mean_turnover"]),
                "wider_active_cap_mean_turnover": float(mid["mean_turnover"]),
                "abstention_cap_mean_turnover": float(high["mean_turnover"]),
                "current_cap_test_net": low["test_net"],
                "wider_active_cap_test_net": mid["test_net"],
                "abstention_cap_test_net": high["test_net"],
            }
            for index, (low, mid, high) in enumerate(
                zip(capped, wider, open_cap, strict=True)
            )
        ],
    }


def _holm_adjust(contrasts: list[dict[str, Any]]) -> None:
    ordered = sorted(range(len(contrasts)), key=lambda index: contrasts[index]["raw_p"])
    running_max = 0.0
    count = len(contrasts)
    for rank, index in enumerate(ordered):
        adjusted = min(1.0, (count - rank) * contrasts[index]["raw_p"])
        running_max = max(running_max, adjusted)
        contrasts[index]["holm_adjusted_p"] = running_max


def _assert_exact_zero_process(seed: int, n_bars: int) -> None:
    trend_zero = _generate_recovery_path("trend", seed, n_bars, 0.0)
    explicit_null = _generate_recovery_path("null", seed, n_bars, 0.0)
    for name in ("timestamps", "open", "high", "low", "close", "volume", "spread_cost"):
        left = getattr(trend_zero.dataset, name)
        right = getattr(explicit_null.dataset, name)
        if not np.array_equal(left, right):
            raise RuntimeError(f"S=0 exact-null preflight failed for {name}")
    if not np.array_equal(trend_zero.features, explicit_null.features):
        raise RuntimeError("S=0 exact-null preflight failed for features")


def run_signal_decay_abstention(
    seed: int = 62_023,
    generations: int = 12,
    train_clusters: int = 30,
    test_paths_per_cluster: int = 20,
    pop_size: int = 16,
    n_bars: int = 1_600,
    train_end: int = 1_050,
) -> dict[str, Any]:
    """Compare current threshold bounds with a threshold that can choose flat."""
    if min(generations, train_clusters, test_paths_per_cluster, pop_size) <= 0:
        raise ValueError("generation, cluster, test-path, and population counts must be positive")
    if train_clusters != 30:
        raise ValueError("the frozen t interval and six primary contrasts require 30 clusters")
    if not (130 < train_end <= n_bars - 2):
        raise ValueError("training boundary is invalid")

    _assert_exact_zero_process(_derived_seed(seed, 91), n_bars)
    metrics: dict[tuple[str, float, str], dict[str, list[dict[str, Any]]]] = {}
    for condition in TEST_CONDITIONS:
        for cost_multiplier in COST_MULTIPLIERS:
            for policy_name in ENTRY_CAPS:
                metrics[(condition, cost_multiplier, policy_name)] = {"clusters": []}

    for train_group, train_strength in TRAIN_STRENGTHS.items():
        associated_conditions = [
            name for name, (group, _) in TEST_CONDITIONS.items() if group == train_group
        ]
        for train_index in range(train_clusters):
            model_index = (0 if train_group == "signal" else train_clusters) + train_index
            train_seed = _derived_seed(seed, 1, model_index)
            train_path = _generate_recovery_path("trend", train_seed, n_bars, train_strength)
            weights, center, signal_scale = fit_regularized_direction_core(
                train_path.features,
                train_path.dataset.open,
                train_end,
                direction_indices=DIRECTION_INDICES,
            )
            optimizer_seed = _derived_seed(seed, 3, model_index)
            for cost_multiplier in COST_MULTIPLIERS:
                for policy_name, entry_cap in ENTRY_CAPS.items():
                    genes, _ = _evolve_thresholds(
                        train_path.features,
                        train_path.dataset,
                        train_end,
                        weights,
                        center,
                        signal_scale,
                        cost_multiplier,
                        entry_cap,
                        optimizer_seed,
                        generations,
                        pop_size,
                    )
                    thresholds = decode_thresholds(genes, entry_cap)
                    for condition in associated_conditions:
                        _, test_strength = TEST_CONDITIONS[condition]
                        net: list[float] = []
                        turnover: list[float] = []
                        for test_index in range(test_paths_per_cluster):
                            test_seed = _derived_seed(seed, 2, model_index, test_index)
                            test_path = _generate_recovery_path(
                                "trend", test_seed, n_bars, test_strength
                            )
                            result = _evaluate_cluster(
                                test_path.features,
                                test_path.dataset,
                                weights,
                                center,
                                signal_scale,
                                genes,
                                cost_multiplier,
                                entry_cap,
                            )
                            net.append(float(result["net_return"]))
                            turnover.append(float(result["turnover"]))
                        metrics[(condition, cost_multiplier, policy_name)]["clusters"].append(
                            {
                                "train_index": train_index,
                                "train_strength": train_strength,
                                "thresholds": vars(thresholds),
                                "mean_net": float(np.mean(net)),
                                "mean_turnover": float(np.mean(turnover)),
                                "test_net": net,
                            }
                        )

    cells = []
    lookup: dict[tuple[str, float], dict[str, Any]] = {}
    for condition in TEST_CONDITIONS:
        for cost_multiplier in COST_MULTIPLIERS:
            cell = _summarize(
                condition,
                cost_multiplier,
                metrics[(condition, cost_multiplier, "current_cap")]["clusters"],
                metrics[(condition, cost_multiplier, "wider_active_cap")]["clusters"],
                metrics[(condition, cost_multiplier, "abstention_cap")]["clusters"],
            )
            lookup[(condition, cost_multiplier)] = cell
            cells.append(cell)

    primary = []
    for condition, cost_multiplier in PRIMARY_CONTRASTS:
        cell = lookup[(condition, cost_multiplier)]
        primary.append(
            {
                "condition": condition,
                "cost_multiplier": cost_multiplier,
                "raw_p": cell["abstention_minus_wider_sign_test_p"],
                "mean_paired_delta": cell["mean_delta_abstention_minus_wider"],
                "paired_delta_t_ci95": cell["abstention_minus_wider_t_ci95"],
            }
        )
    _holm_adjust(primary)

    return {
        "experiment": "signal_decay_and_abstention_sensitivity",
        "seed": seed,
        "data_scope": "controlled synthetic paths only; no historical FX or holdout data",
        "protocol": {
            "train_strengths": TRAIN_STRENGTHS,
            "test_conditions": {
                key: {"train_group": value[0], "test_strength": value[1]}
                for key, value in TEST_CONDITIONS.items()
            },
            "cost_multipliers": list(COST_MULTIPLIERS),
            "entry_caps": ENTRY_CAPS,
            "train_clusters": train_clusters,
            "test_paths_per_cluster": test_paths_per_cluster,
            "generations": generations,
            "population": pop_size,
            "train_end_exclusive": train_end,
            "train_test_purge_bars": 2,
            "cost_per_order_at_C1": 0.000065,
            "primary_contrasts": [
                {"condition": condition, "cost_multiplier": cost}
                for condition, cost in PRIMARY_CONTRASTS
            ],
            "inference": (
                "paired cluster-mean t intervals (df=29); exact two-sided sign tests with Holm adjustment over six predeclared contrasts"
            ),
            "rng": "SeedSequence-separated training paths, test paths, and CMA-ES; common paths and optimizer streams paired across conditions and caps",
            "scope_limit": "uses the low-dimensional synthetic evaluator, not the Numba FX execution-schedule engine",
        },
        "exact_s0_control_preflight": "passed: trend S=0 and explicit null S=0 produce identical arrays/features for the same seed",
        "cells": cells,
        "primary_contrasts": primary,
    }


def render_report(result: dict[str, Any]) -> str:
    protocol = result["protocol"]
    lines = [
        "# Signal decay and abstention sensitivity",
        "",
        "## Scope and protocol",
        "",
        "This is a synthetic-only study. It trains the Ridge direction core and CMA-ES thresholds at signal strength 0.5, then tests stationary (0.5), decayed (0.15), and collapsed (0.0) signals. A separate null control trains and tests at 0.0. All paths use the same trend generator; at S=0 it is exactly identical to the explicit null process.",
        "",
        f"Three paired parameterizations use entry ceilings 0.60, 0.99, and 1.05. Because `decode_thresholds` linearly rescales the full sigmoid output range when the ceiling changes, 1.05 versus 0.99 also changes interior thresholds and CMA-ES search geometry; it is not an isolated causal ablation of the flat option. Scores are bounded by tanh to [-1, 1], so only the 1.05 arm can represent a guaranteed-flat policy. There is no minimum-trade reward. The arms use {protocol['train_clusters']} independent training clusters, {protocol['test_paths_per_cluster']} held-out synthetic paths per cluster, CMA-ES {protocol['generations']} generations × {protocol['population']} candidates, and costs C=0, 1, 5. Random streams are separated by SeedSequence domain and reused intentionally for paired comparisons.",
        "",
        "Six primary contrasts were fixed in advance: 1.05 minus 0.99 for decay and collapse at C=1 and C=5, and stationary and null controls at C=1. They compare two decoder parameterizations, not the causal effect of adding only a flat option. Intervals are unadjusted paired cluster-mean Student t intervals (df=29); exact two-sided sign tests on cluster effects receive Holm adjustment across those six contrasts. The t intervals target the mean; sign tests target the direction/median and can disagree. Remaining cells are descriptive. Returns are cumulative log-return approximations after relative transaction costs, not compounded simple returns.",
        "",
        "## Results",
        "",
        "| Test condition | C | Net cap 0.60 | Net cap 0.99 | Net cap 1.05 | 1.05−0.60 | 1.05−0.99 | 95% t interval for 1.05−0.99 | Positive clusters (1.05−0.99) | Turnover 0.60 / 0.99 / 1.05 | Flat models at 1.05 | Holm p (primary) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    primary_lookup = {
        (item["condition"], item["cost_multiplier"]): item
        for item in result["primary_contrasts"]
    }
    null_stress = next(
        cell for cell in result["cells"]
        if cell["condition"] == "null" and cell["cost_multiplier"] == 5.0
    )
    all_primary_non_significant = all(
        item["holm_adjusted_p"] >= 0.05 for item in result["primary_contrasts"]
    )
    for cell in result["cells"]:
        interval = cell["abstention_minus_wider_t_ci95"]
        primary = primary_lookup.get((cell["condition"], cell["cost_multiplier"]))
        holm = "—" if primary is None else f'{primary["holm_adjusted_p"]:.4g}'
        lines.append(
            f'| {cell["condition"]} | {cell["cost_multiplier"]:g} | '
            f'{cell["mean_net_current_cap"]:.4%} | {cell["mean_net_wider_active_cap"]:.4%} | '
            f'{cell["mean_net_abstention_cap"]:.4%} | '
            f'{cell["mean_delta_abstention_minus_current"]:.4%} | '
            f'{cell["mean_delta_abstention_minus_wider"]:.4%} | '
            f'[{interval[0]:.4%}, {interval[1]:.4%}] | '
            f'{cell["positive_abstention_minus_wider_clusters"]}/30 | '
            f'{cell["current_cap_mean_turnover"]:.1f} / {cell["wider_active_cap_mean_turnover"]:.1f} / '
            f'{cell["abstention_cap_mean_turnover"]:.1f} | '
            f'{cell["abstention_cap_flat_models"]}/30 | {holm} |'
        )
    lines.extend(
        [
            "",
            "## Primary contrast details",
            "",
            "| Condition | C | Mean delta 1.05−0.99 | t interval | Sign-test p | Holm-adjusted p |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for item in result["primary_contrasts"]:
        ci = item["paired_delta_t_ci95"]
        lines.append(
            f'| {item["condition"]} | {item["cost_multiplier"]:g} | '
            f'{item["mean_paired_delta"]:.4%} | [{ci[0]:.4%}, {ci[1]:.4%}] | '
            f'{item["raw_p"]:.4g} | {item["holm_adjusted_p"]:.4g} |'
        )
    lines.extend(
        [
            "",
            "## Interpretation limits",
            "",
            (
                "Across the six predeclared primary contrasts, none of the Holm-adjusted sign-test p-values is below 0.05. "
                "This shows no detected consistent difference between the two decoder parameterizations; because their interior mappings differ, it "
                if all_primary_non_significant
                else "At least one predeclared primary contrast passes Holm-adjusted sign testing. "
                "Because the interior mappings of the two decoder parameterizations differ, this "
            )
            + "does not isolate a causal flat-option effect and does not establish equivalence. "
            + f'In the C=5 null control, increasing the ceiling from 0.60 to 0.99 changes mean turnover from {null_stress["current_cap_mean_turnover"]:.1f} to {null_stress["wider_active_cap_mean_turnover"]:.1f} and mean net return from {null_stress["mean_net_current_cap"]:.2%} to {null_stress["mean_net_wider_active_cap"]:.2%}. '
            + f'The 1.05 arm has mean net return {null_stress["mean_net_abstention_cap"]:.2%}; its paired increment over 0.99 is {null_stress["mean_delta_abstention_minus_wider"]:.2%} with t interval [{null_stress["abstention_minus_wider_t_ci95"][0]:.2%}, {null_stress["abstention_minus_wider_t_ci95"][1]:.2%}]. '
            + f'{null_stress["abstention_cap_flat_models"]} of 30 1.05 models remain fully flat across all their test paths, versus no guaranteed-flat models under the 0.99 cap.',
            "",
            "The Ridge direction core is fit on the same training bars used to optimize CMA-ES thresholds, so the null result includes in-sample score/threshold selection optimism. A follow-up should cross-fit or chronologically separate Ridge-score production from threshold selection. These results describe a stationary synthetic trend generator with controlled signal decay; they do not estimate historical FX performance. Costs are a constant synthetic half-spread plus commission; this experiment does not call the production FX spread schedule or Numba backtest engine.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=62_023)
    parser.add_argument("--out-json", type=Path, default=Path("experiments/signal_decay_abstention_result.json"))
    parser.add_argument("--out-report", type=Path, default=Path("experiments/signal_decay_abstention_report.md"))
    args = parser.parse_args()
    result = run_signal_decay_abstention(seed=args.seed)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.out_report.write_text(render_report(result), encoding="utf-8")
    print(render_report(result))


if __name__ == "__main__":
    main()
