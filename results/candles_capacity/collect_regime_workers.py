"""Collect worker weights into the local frozen-input evaluation directory."""

import hashlib
import shutil
from pathlib import Path

root = Path(__file__).resolve().parent
source = root / "worker-results"
target = root / "raw" / "regime_models"
target.mkdir(parents=True, exist_ok=True)

for artifact in sorted(source.glob("*/*.npz")) + sorted(source.glob("*/*.json")):
    destination = target / artifact.name
    if destination.exists():
        current = hashlib.sha256(destination.read_bytes()).hexdigest()
        incoming = hashlib.sha256(artifact.read_bytes()).hexdigest()
        if current != incoming:
            raise SystemExit(f"Refusing conflicting worker artifact: {artifact.name}")
        continue
    shutil.copy2(artifact, destination)

models = list(target.glob("*.npz"))
metadata = list(target.glob("*.json"))
print(f"Collected {len(models)} models and {len(metadata)} metadata files into {target}")
