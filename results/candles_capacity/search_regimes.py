"""Train annual H1 models on predeclared trailing and expanding windows."""

import json
import argparse
import time
from datetime import datetime, timezone

import numpy as np
from device import accelerated, wf
from regime_data import read_prices_before
from universe import b, configuration, root, subset

b.champions, b.stats = [], []
wf._policy_kernels = accelerated

all_pairs = ["EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDCAD"]
windows = (3, 5, 10, "all")
years = range(2019, 2025)

parser = argparse.ArgumentParser()
parser.add_argument("--pairs", default=",".join(all_pairs))
parser.add_argument("--output-dir", default="raw/regime_models")
args = parser.parse_args()
pairs = [pair.strip().upper() for pair in args.pairs.split(",") if pair.strip()]
if not pairs or len(set(pairs)) != len(pairs) or not set(pairs) <= set(all_pairs):
    parser.error("--pairs must be a non-empty, duplicate-free subset of the five FX pairs")
out = root / args.output_dir
if not out.is_absolute():
    out = (root / args.output_dir).resolve()
out.mkdir(parents=True, exist_ok=True)


def index_of_year(ds, year):
    return int(np.searchsorted(ds.timestamps, b.timestamp(year)))


def prepare_fold(ds, year, window, cfg, pair):
    wf_cfg = cfg.walk_forward
    y = index_of_year(ds, year)
    validation_start = index_of_year(ds, year - 1)
    purge = wf_cfg.purge_bars
    validation_end = y - 2 * purge
    test_start = validation_end + purge
    test_end = test_start + 2

    first_year = 2010 if window == "all" else year - 1 - int(window)
    train_start = max(index_of_year(ds, first_year), wf_cfg.warmup_bars)
    train_end = validation_start - purge
    base = train_start - wf_cfg.warmup_bars
    stop = test_end + 2
    assert 0 <= base < train_start < train_end < validation_start < validation_end
    assert test_start >= validation_end and stop <= y

    wf_cfg.train_bars = train_end - train_start
    wf_cfg.val_bars = validation_end - validation_start
    wf_cfg.test_bars = wf_cfg.step_bars = 2
    # Keep each model's evaluation budget fixed when jobs are split across hosts.
    wf_cfg.episodes_per_gen = len(all_pairs)
    assert wf_cfg.train_bars > wf_cfg.episode_len
    assert wf_cfg.val_bars > wf_cfg.episode_len
    metadata = {
        "window": str(window),
        "pair": pair,
        "test_year": year,
        "train_start_utc": datetime.fromtimestamp(
            int(ds.timestamps[train_start]), timezone.utc
        ).isoformat(),
        "train_end_exclusive_utc": datetime.fromtimestamp(
            int(ds.timestamps[train_end]), timezone.utc
        ).isoformat(),
        "validation_start_utc": datetime.fromtimestamp(
            int(ds.timestamps[validation_start]), timezone.utc
        ).isoformat(),
        "validation_end_exclusive_utc": datetime.fromtimestamp(
            int(ds.timestamps[validation_end]), timezone.utc
        ).isoformat(),
        "train_bars": wf_cfg.train_bars,
        "validation_bars": wf_cfg.val_bars,
        "episodes_per_gen": wf_cfg.episodes_per_gen,
    }
    return subset(ds, base, stop), metadata


for pair in pairs:
    pair_idx = all_pairs.index(pair)
    for year in years:
        history = read_prices_before(pair, "H1", year)
        for window_idx, window in enumerate(windows):
            name = f"{pair}_H1_w{window}_Y{year}"
            dest = out / f"{name}.json"
            if dest.exists() and dest.with_suffix(".npz").exists():
                existing = json.loads(dest.read_text())
                if "train_start_utc" in existing:
                    continue
                dest.unlink()
                dest.with_suffix(".npz").unlink()
            seed = 2_701_010 + pair_idx * 100_000 + (year - 2019) * 100 + window_idx
            cfg = configuration("H1", 128, 4, seed)
            cfg.policy.n_hidden = 8
            ds, metadata = prepare_fold(history, year, window, cfg, pair)
            metadata["training_seed"] = seed
            print(time.strftime("%FT%T"), name, "start", flush=True)
            b.run_case(cfg, ds, dest)
            summary = json.loads(dest.read_text())
            summary.update(metadata)
            dest.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
            print(time.strftime("%FT%T"), name, "done", flush=True)
