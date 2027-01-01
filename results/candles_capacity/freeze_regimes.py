"""Lock all annual-window models before scoring any test year."""

import json
from datetime import datetime, timezone
from hashlib import sha256

from universe import root

project = root.parents[1]
raw = root / "raw"
pairs = ["EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDCAD"]
windows = (3, 5, 10, "all")
years = range(2019, 2025)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    dest = raw / "regime_frozen.json"
    if dest.exists():
        raise FileExistsError(dest)
    directory = raw / "regime_models"
    models = sorted(directory.glob("*.npz"))
    expected = {
        f"{pair}_H1_w{window}_Y{year}.npz"
        for pair in pairs
        for window in windows
        for year in years
    }
    assert {p.name for p in models} == expected
    metadata = sorted(directory.glob("*.json"))
    expected_metadata = {p.removesuffix(".npz") + ".json" for p in expected}
    assert {p.name for p in metadata} == expected_metadata
    code = [
        root / "search_regimes.py",
        root / "regime_data.py",
        root / "freeze_regimes.py",
        root / "evaluate_regimes.py",
        root / "report_regimes.py",
        root / "regime_windows_plan.md",
        root / "worker_plan.md",
        root / "worker_inputs.json",
        root / "verify_worker_inputs.py",
        root / "worker-run.sh",
        root / "thermal-run.sh",
        root / "collect_regime_workers.py",
        root / "batch.py",
        root / "device.py",
        root / "universe.py",
        root / "study.toml",
        root / "filters.cu",
        project / "src/evo_trader/config.py",
        project / "src/evo_trader/data/loader.py",
        project / "src/evo_trader/evaluation/ensemble.py",
        project / "src/evo_trader/evaluation/multi_pair.py",
        project / "src/evo_trader/evaluation/walk_forward.py",
        project / "src/evo_trader/evaluation/walk_forward_splits.py",
        project / "src/evo_trader/optimizers/ga.py",
        project / "src/evo_trader/policies/mlp.py",
    ]
    capacity_lock = raw / "frozen.json"
    data = {
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "n_models": len(models),
        "capacity_lock_sha256": digest(capacity_lock),
        "models": {p.name: digest(p) for p in models},
        "run_metadata": {p.name: digest(p) for p in metadata},
        "code": {str(p.relative_to(project)): digest(p) for p in code},
    }
    dest.write_text(json.dumps(data, indent=2) + "\n")
    print(dest, data["n_models"], data["frozen_utc"])
