"""What identifies a run: library versions, code revision and unique result files."""

from __future__ import annotations

import json
import platform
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


def write_once(path: Path, result: dict[str, object]) -> None:
    """Write a result file; an existing one is never replaced."""
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
