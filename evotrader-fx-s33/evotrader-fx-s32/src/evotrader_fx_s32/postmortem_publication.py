from __future__ import annotations

import os
from pathlib import Path


def publish_completion_marker(path: Path, payload: str) -> None:
    """Publish the completion marker atomically and durably in its directory."""
    temp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temp_path.open("w", encoding="utf-8") as marker_file:
        marker_file.write(payload)
        marker_file.flush()
        os.fsync(marker_file.fileno())
    os.replace(temp_path, path)
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def sync_output_bundle(directory: Path) -> None:
    """Flush the report files and directory entries before marking a run complete."""
    for artifact in directory.iterdir():
        if artifact.is_file():
            with artifact.open("rb") as artifact_file:
                os.fsync(artifact_file.fileno())
    directory_fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
