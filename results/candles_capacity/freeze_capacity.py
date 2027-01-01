"""Lock all factorial cells and training artifacts before evaluation."""

import json
from datetime import datetime, timezone
from hashlib import sha256

from universe import root

raw = root / "raw"
pairs = ["EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDCAD"]
frames = ["M15", "H1", "H4"]
capacities = [4, 8, 16, 32]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    dest = raw / "frozen.json"
    if dest.exists():
        raise FileExistsError(dest)
    models = sorted((raw / "registered_models").glob("*.npz"))
    expected = {
        f"{mode}_{pair}_{tf}_128_h{hidden}.npz"
        for mode in ("single", "shared")
        for pair in (pairs if mode == "single" else ["EURUSD"])
        for tf in frames
        for hidden in capacities
    }
    assert {p.name for p in models} == expected
    metadata = sorted((raw / "registered_models").glob("*.json"))
    expected_metadata = {p.removesuffix(".npz") + ".json" for p in expected}
    assert {p.name for p in metadata} == expected_metadata
    project = root.parents[1]
    dependencies = [
        root / "filters.cu",
        project / "src/evo_trader/config.py",
        project / "src/evo_trader/data/loader.py",
        project / "src/evo_trader/evaluation/ensemble.py",
        project / "src/evo_trader/evaluation/multi_pair.py",
        project / "src/evo_trader/evaluation/walk_forward.py",
        project / "src/evo_trader/optimizers/ga.py",
        project / "src/evo_trader/policies/candles.py",
        project / "src/evo_trader/policies/mlp.py",
        project / "results/candles_20261231/device.py",
        project / "results/candles_20261231/filters.cu",
    ]
    code = [
        root / "batch.py",
        root / "data_prefix.py",
        root / "device.py",
        root / "evaluate_capacity.py",
        root / "freeze_capacity.py",
        root / "report_capacity.py",
        root / "search_capacity.py",
        root / "universe.py",
    ]
    data = {
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "n_models": len(models),
        "models": {p.name: digest(p) for p in models},
        "run_metadata": {
            p.name: digest(p) for p in metadata
        },
        "code": {p.name: digest(p) for p in code},
        "dependencies": {
            str(p.relative_to(project)): digest(p) for p in dependencies
        },
        "inputs": {
            p.name: digest(p)
            for p in sorted(raw.glob("*_202[05].csv"))
        },
        "design": digest(root / "design.md"),
    }
    dest.write_text(json.dumps(data, indent=2) + "\n")
    print(dest, data["n_models"], data["frozen_utc"])
