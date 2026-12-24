"""Technical dry run of the perpetual formula pilot on invented data.

It checks that the core computes correctly and repeatably and measures the run time. It
deliberately reports nothing about how well the evolution performs, so that its result cannot
influence the preregistered rules.

Usage: python -m experiments.perp_pilot_dry_run --output dry_run.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numba
import numpy as np

from evo_trader.perp_pilot.arms import run_evo, simple_arm_scores, evaluation_returns
from evo_trader.perp_pilot.daily import DailyBars, build_panel
from evo_trader.perp_pilot.decision import (
    PERMUTATIONS,
    PLANTED_DATASETS,
    decide,
    evaluate_gates,
)
from evo_trader.perp_pilot.evolution import Found, training_fitness
from evo_trader.perp_pilot.panel import WeeklyPanel, Window, permute_returns, evaluation_windows
from evo_trader.perp_pilot.planted import calibrate_strength
from evo_trader.perp_pilot.portfolio import BASE_COST, STRESS_COST
from evo_trader.perp_pilot.statistics import seeded_rng
from evo_trader.perp_pilot.synthetic import synthetic_bars

# Streams of P-38; the real study uses the same ones on real outcomes.
PERMUTATION_STREAM = 2
PLANTED_STREAM = 3
_CUT_WEEK = 120


def _future_is_ignored(bars: DailyBars, panel: WeeklyPanel) -> bool:
    """Change all bars from one Monday on and compare every signal up to that Monday."""
    cut = int((panel.weeks[_CUT_WEEK] - bars.dates[0]) / np.timedelta64(1, "D"))
    rng = np.random.default_rng(0)
    close, volume, funding = bars.close.copy(), bars.volume.copy(), bars.funding.copy()
    close[cut:] *= rng.uniform(0.2, 5.0, close[cut:].shape)
    volume[cut:] *= rng.uniform(0.0, 9.0, volume[cut:].shape)
    funding[cut:] += rng.normal(0.0, 0.01, funding[cut:].shape)
    changed = build_panel(replace(bars, close=close, volume=volume, funding=funding))
    last = _CUT_WEEK + 1
    return (
        np.array_equal(panel.symbol_ids[:last], changed.symbol_ids[:last])
        and np.array_equal(panel.feature_ranks[:, :last], changed.feature_ranks[:, :last])
        and not np.array_equal(panel.feature_ranks[:, last:], changed.feature_ranks[:, last:])
    )


def _timed_search(
    panel: WeeklyPanel,
    windows: list[Window],
    generations: int,
    mapper: Callable[..., Iterable[Found]],
) -> tuple[np.ndarray, list[Found], float]:
    started = time.perf_counter()
    scores, found = run_evo(panel, windows, mapper, generations)
    return scores, found, time.perf_counter() - started


def run_dry_run(seed: int, workers: int, generations: int, timing_runs: int) -> dict[str, object]:
    """Exercise every part of the core once and return checks and timings."""
    bars = synthetic_bars(seed)
    panel = build_panel(bars)
    windows = evaluation_windows(panel.weeks)
    checks = {"future_is_ignored": _future_is_ignored(bars, panel)}

    seconds = []
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(_warm_up, range(workers)))
        scores, found, _ = _timed_search(panel, windows, generations, pool.map)
        repeated, found_again, _ = _timed_search(panel, windows, generations, pool.map)
        checks["repeat_is_identical"] = found == found_again and np.array_equal(scores, repeated)
        for number in range(1, timing_runs + 1):
            shuffled = permute_returns(panel, seeded_rng(PERMUTATION_STREAM, number))
            seconds.append(_timed_search(shuffled, windows, generations, pool.map)[2])

    all_scores = {"EVO": scores, **simple_arm_scores(panel, windows)}
    returns = {
        name: evaluation_returns(panel, windows, values, BASE_COST)
        for name, values in all_scores.items()
    }
    stress = evaluation_returns(panel, windows, scores, STRESS_COST)
    checks["176_test_weeks"] = all(len(values) == 176 for values in returns.values())
    checks["higher_cost_lowers_return"] = bool(stress.mean() < returns["EVO"].mean())
    weeks = panel.weeks[windows[0].test_start :]
    gates = evaluate_gates(weeks, returns, stress, np.zeros(PERMUTATIONS))
    checks["decision_is_reached"] = bool(decide(gates, lambda: 0.0))

    shuffled_sets = [
        permute_returns(panel, seeded_rng(PLANTED_STREAM, number))
        for number in range(1, PLANTED_DATASETS + 1)
    ]
    checks["planted_strength_is_found"] = calibrate_strength(shuffled_sets, windows) > 0

    full_searches = 1 + PERMUTATIONS + PLANTED_DATASETS
    return {
        "checks": checks,
        "timing": {
            "workers": workers,
            "generations": generations,
            "seconds_per_full_search": round(float(np.median(seconds)), 1),
            "full_searches_in_study": full_searches,
            "projected_study_minutes": round(float(np.median(seconds)) * full_searches / 60, 1),
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "numba": numba.__version__,
        },
    }


def _warm_up(_: int) -> None:
    """Compile the numeric kernels in a worker before anything is timed."""
    panel = build_panel(synthetic_bars(0))
    training_fitness((0,), panel.slice(0, 60))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--generations", type=int, default=30)
    parser.add_argument("--timing-runs", type=int, default=3)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    result = run_dry_run(
        arguments.seed, arguments.workers, arguments.generations, arguments.timing_runs
    )
    text = json.dumps(result, indent=2) + "\n"
    if arguments.output:
        arguments.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if all(result["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
