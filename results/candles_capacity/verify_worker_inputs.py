"""Verify local H1 prefixes against the public, data-free worker manifest."""

import hashlib
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
pairs = [part.strip().upper() for part in sys.argv[1].split(",") if part.strip()]
manifest = json.loads((root / "worker_inputs.json").read_text())
errors = []
for pair in pairs:
    for cutoff in (2020, 2025):
        name = f"{pair}_H1_{cutoff}.csv"
        path = root / "raw" / name
        if not path.is_file():
            errors.append(f"missing: {name}")
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        expected = manifest["inputs"].get(name)
        if actual != expected:
            errors.append(f"hash mismatch: {name}")
if errors:
    raise SystemExit("Input verification failed:\n" + "\n".join(errors))
print(f"Verified {2 * len(pairs)} H1 prefixes for {','.join(pairs)}")
