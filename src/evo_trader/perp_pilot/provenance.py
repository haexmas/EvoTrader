"""What identifies a run: library versions, code revision and unique result files."""

from __future__ import annotations

import json
import math
import os
import platform
import re
import subprocess
from pathlib import Path

import numba
import numpy as np


def library_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "numba": numba.__version__,
    }


def clean_commit() -> str:
    """The checked-out commit; refuses changed tracked files, which no commit describes."""

    def git(*arguments: str) -> str:
        command = ["git", "-C", str(Path(__file__).parent), *arguments]
        return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()

    if git("status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("commit all changes before a study run")
    return git("rev-parse", "HEAD")


def open_predecessor(path: Path, step: str, commit: str) -> dict[str, object]:
    """The result of the step before, if it left the study open on the same commit."""
    result = json.loads(path.read_text(encoding="utf-8"))
    if result["step"] != step:
        raise ValueError(f"{path.name} is not a result of the step {step!r}")
    if result["outcome"] is not None:
        raise ValueError(f"the study already ended with {result['outcome']}")
    if result["commit"] != commit:
        raise ValueError(f"{path.name} was made with another commit")
    return result


def require_same_data(record: dict[str, object], before: dict[str, object]) -> None:
    """Refuse input data whose checksums differ from the step before."""
    now, then = record["sha256"], before["data"]["sha256"]
    if any(now[name] != then.get(name) for name in ("development_files", "exchange_info")):
        raise ValueError("the input data changed since the step before")


def register_id(value: str) -> str:
    """An entry number of the research register, for the command line."""
    if not re.fullmatch(r"S-\d{4}", value):
        raise ValueError("expected a register entry such as S-0001")
    return value


def _without_nan(value: object) -> object:
    """``value`` with None for undefined numbers, such as the Sharpe ratio of constant returns."""
    if isinstance(value, dict):
        return {key: _without_nan(each) for key, each in value.items()}
    if isinstance(value, (list, tuple)):
        return [_without_nan(each) for each in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def write_once(path: Path, result: dict[str, object]) -> None:
    """Write a result file; it appears complete or not at all and replaces no other."""
    draft = path.with_name(f".{path.name}.{os.getpid()}")
    try:
        with draft.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(_without_nan(result), indent=2, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(draft, path)
    finally:
        draft.unlink(missing_ok=True)


def claim_once(path: Path, claim: dict[str, object]) -> None:
    """Bind a step to its inputs; only a repetition with the same inputs may follow (P-42)."""
    try:
        write_once(path, claim)
    except FileExistsError:
        if json.loads(path.read_text(encoding="utf-8")) != claim:
            raise ValueError(f"{path.name}: this look was already taken on other inputs") from None
