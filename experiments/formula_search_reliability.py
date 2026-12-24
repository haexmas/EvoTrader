"""Run one stage of the reliability study of the formula search on shuffled returns.

    python -m experiments.formula_search_reliability stage1 --development DIR \
        --exchange-info FILE --register-id S-NNNN --output stage1.json
    python -m experiments.formula_search_reliability stage2 --development DIR \
        --exchange-info FILE --stage1 stage1.json --output stage2.json

Both stages refuse to replace their result file. Stage 2 also refuses to follow a stage 1 that
ended the study, ran on other data or ran on another commit.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from evo_trader.perp_pilot.local_data import load_development_bars
from evo_trader.perp_pilot.provenance import (
    clean_commit,
    library_versions,
    open_predecessor,
    register_id,
    require_same_data,
    write_once,
)
from evo_trader.perp_pilot.reliability import confirmable_variant, run_stage1, run_stage2


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    stages = parser.add_subparsers(dest="step", required=True)
    for name in ("stage1", "stage2"):
        stage = stages.add_parser(name)
        stage.add_argument("--development", type=Path, required=True)
        stage.add_argument("--exchange-info", type=Path, required=True)
        stage.add_argument("--output", type=Path, required=True)
        stage.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
        if name == "stage1":
            stage.add_argument("--register-id", type=register_id, required=True)
        else:
            stage.add_argument("--stage1", type=Path, required=True)
    return parser.parse_args()


def _with_progress(mapper: Callable[..., Iterable], started: float) -> Callable[..., Iterator]:
    """Report finished jobs and elapsed time, never a result."""

    def mapped(function: Callable, jobs: Iterable) -> Iterator:
        waiting = list(jobs)
        for number, result in enumerate(mapper(function, waiting), start=1):
            if number % 25 == 0 or number == len(waiting):
                minutes = (time.perf_counter() - started) / 60
                line = f"{function.__name__}: {number}/{len(waiting)}, {minutes:.1f} min"
                print(line, file=sys.stderr, flush=True)
            yield result

    return mapped


def main() -> int:
    arguments = _parse_arguments()
    if arguments.output.exists():
        raise SystemExit(f"{arguments.output} already exists; a stage runs once")
    commit = clean_commit()
    started = time.perf_counter()
    before = None
    if arguments.step == "stage2":
        before = open_predecessor(arguments.stage1, "stage1", commit)
        variant = confirmable_variant(before)
    loaded = load_development_bars(arguments.development, arguments.exchange_info)
    if before:
        require_same_data(loaded.record, before)
    with ProcessPoolExecutor(arguments.workers) as pool:
        mapper = _with_progress(pool.map, started)
        if before:
            result = run_stage2(loaded.bars, variant, mapper)
        else:
            result = run_stage1(loaded.bars, mapper)
    write_once(
        arguments.output,
        {
            "step": arguments.step,
            "commit": commit,
            "register_id": before["register_id"] if before else arguments.register_id,
            "versions": library_versions(),
            "seconds": round(time.perf_counter() - started, 1),
            "data": loaded.record,
            **result,
        },
    )
    print(f"{arguments.step}: outcome {result['outcome'] or 'open, stage 2 allowed'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
