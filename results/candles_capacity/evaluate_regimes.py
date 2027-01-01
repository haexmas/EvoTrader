"""Score frozen annual-window ensembles only after their model lock exists."""

import json
from hashlib import sha256

import numpy as np
import pandas as pd
from evaluate_capacity import score_one, signal_functions, verify_capacity_lock
from universe import annual, b, configuration, read_prices, root

raw = root / "raw"
pairs = ["EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDCAD"]
windows = (3, 5, 10, "all")
years = range(2019, 2025)


def verify_regime_lock():
    verify_capacity_lock()
    lock_path = raw / "regime_frozen.json"
    lock = json.loads(lock_path.read_text())
    if lock["n_models"] != 120:
        raise ValueError("Regime lock does not contain all 120 model cells.")
    for key in ("models", "run_metadata"):
        for name, expected in lock[key].items():
            path = raw / "regime_models" / name
            if sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Frozen regime artifact changed: {name}")
    project = root.parents[1]
    for name, expected in lock["code"].items():
        if sha256((project / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen regime code changed: {name}")
    capacity_lock = raw / "frozen.json"
    if sha256(capacity_lock.read_bytes()).hexdigest() != lock["capacity_lock_sha256"]:
        raise ValueError("Capacity lock changed after the regime freeze.")


def load_ensemble(path):
    with np.load(path) as arrays:
        return arrays["ensemble"][None, :, :].copy()


def evaluate():
    verify_regime_lock()
    target = raw / "regime_scores"
    target.mkdir(exist_ok=True)
    for pair in pairs:
        full = read_prices(pair, "H1", 2025)
        for year in years:
            out = target / f"{pair}_H1_{year}.csv"
            if out.exists():
                continue
            cfg = configuration("H1", 128, 4)
            cfg.policy.n_hidden = 8
            market = b.prepare_market_data(annual(full, year), cfg)
            signals = signal_functions(8)
            records = []

            base_path = raw / "regime_models" / f"{pair}_H1_wall_Y2019.npz"
            baseline = load_ensemble(base_path)
            row = score_one(market, cfg, baseline, signals, verify=True)[0]
            row.update(
                pair=pair,
                tf="H1",
                year=year,
                window="static_all_2010_2017",
                parameters=188,
                model_sha256=sha256(base_path.read_bytes()).hexdigest(),
            )
            records.append(row)

            for window in windows:
                path = raw / "regime_models" / f"{pair}_H1_w{window}_Y{year}.npz"
                bots = load_ensemble(path)
                row = score_one(market, cfg, bots, signals, verify=True)[0]
                row.update(
                    pair=pair,
                    tf="H1",
                    year=year,
                    window=str(window),
                    parameters=188,
                    model_sha256=sha256(path.read_bytes()).hexdigest(),
                )
                records.append(row)

            pd.DataFrame(records).to_csv(out.with_suffix(".tmp"), index=False)
            out.with_suffix(".tmp").replace(out)
            print(out.name, len(records), flush=True)
    scores = pd.concat(
        [pd.read_csv(p) for p in sorted(target.glob("*.csv"))], ignore_index=True
    )
    scores.to_csv(raw / "regime_scores.csv", index=False)


if __name__ == "__main__":
    evaluate()
