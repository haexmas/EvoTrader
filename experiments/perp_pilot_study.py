"""Run one step of the perpetual formula pilot on local market data.

    python -m experiments.perp_pilot_study preflight --development DIR --exchange-info FILE \
        --output preflight.json
    python -m experiments.perp_pilot_study main ... --preflight preflight.json \
        --register-id S-NNNN --output main.json
    python -m experiments.perp_pilot_study veto ... --main main.json --veto DIR \
        --output veto.json

Every step refuses to replace its result file and to follow a step that did not pass, ran on
other data or ran on another commit. The veto step leaves a claim next to the main result, so a
second look on other veto data is refused.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from evo_trader.perp_pilot.local_data import LoadedBars, load_development_bars, load_veto_bars
from evo_trader.perp_pilot.provenance import claim_once, clean_commit, library_versions, write_once
from evo_trader.perp_pilot.study import run_main, run_preflight, run_veto


def _open_predecessor(path: Path, step: str, commit: str) -> dict[str, object]:
    """The result of the step before, if it left the study open on the same commit."""
    result = json.loads(path.read_text(encoding="utf-8"))
    if result["step"] != step:
        raise ValueError(f"{path.name} is not a result of the step {step!r}")
    if result["outcome"] is not None:
        raise ValueError(f"the study already ended with {result['outcome']}")
    if result["commit"] != commit:
        raise ValueError(f"{path.name} was made with another commit")
    return result


def _require_same_data(loaded: LoadedBars, before: dict[str, object]) -> None:
    now = loaded.record["sha256"]
    if any(now[name] != digest for name, digest in before["data"]["sha256"].items()):
        raise ValueError("the input data changed since the step before")


def _register_id(value: str) -> str:
    if not re.fullmatch(r"S-\d{4}", value):
        raise argparse.ArgumentTypeError("expected a register entry such as S-0001")
    return value


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    steps = parser.add_subparsers(dest="step", required=True)
    for name in ("preflight", "main", "veto"):
        step = steps.add_parser(name)
        step.add_argument("--development", type=Path, required=True)
        step.add_argument("--exchange-info", type=Path, required=True)
        step.add_argument("--output", type=Path, required=True)
        step.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
        if name == "main":
            step.add_argument("--preflight", type=Path, required=True)
            step.add_argument("--register-id", type=_register_id, required=True)
        if name == "veto":
            step.add_argument("--main", type=Path, required=True)
            step.add_argument("--veto", type=Path, required=True)
            step.add_argument("--unavailable", nargs="*", default=[])
    return parser.parse_args()


def _run_search_step(arguments: argparse.Namespace, commit: str) -> dict[str, object]:
    before = None
    if arguments.step == "main":
        before = _open_predecessor(arguments.preflight, "preflight", commit)
    loaded = load_development_bars(arguments.development, arguments.exchange_info)
    if before:
        _require_same_data(loaded, before)
    run = run_main if arguments.step == "main" else run_preflight
    with ProcessPoolExecutor(arguments.workers) as pool:
        result = run(loaded.bars, pool.map)
    if arguments.step == "main":
        result["register_id"] = arguments.register_id
    return {"data": loaded.record, **result}


def _run_veto_step(arguments: argparse.Namespace, commit: str) -> dict[str, object]:
    before = _open_predecessor(arguments.main, "main", commit)
    records = []

    def load_bars():
        loaded = load_veto_bars(
            arguments.development, arguments.veto, arguments.exchange_info, arguments.unavailable
        )
        _require_same_data(loaded, before)
        claim = {
            "commit": commit,
            "register_id": before["register_id"],
            "sha256": loaded.record["sha256"],
            "unavailable": loaded.record["unavailable"],
        }
        claim_once(arguments.main.with_suffix(".veto-claim.json"), claim)
        records.append(loaded.record)
        return loaded.bars

    result = run_veto(before, load_bars)
    return {"data": records[0], "register_id": before["register_id"], **result}


def main() -> int:
    arguments = _parse_arguments()
    if arguments.output.exists():
        raise SystemExit(f"{arguments.output} already exists; a step runs once")
    commit = clean_commit()
    started = time.perf_counter()
    run = _run_veto_step if arguments.step == "veto" else _run_search_step
    result = run(arguments, commit)
    write_once(
        arguments.output,
        {
            "step": arguments.step,
            "commit": commit,
            "versions": library_versions(),
            "seconds": round(time.perf_counter() - started, 1),
            **result,
        },
    )
    print(f"{arguments.step}: outcome {result['outcome'] or 'open, next step allowed'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
