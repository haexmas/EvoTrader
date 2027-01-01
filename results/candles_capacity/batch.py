"""Reproduce the fixed-candle experiment with existing EvoTrader training and execution."""

import json
import os
import sys
import time
from dataclasses import fields, replace
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np

from evo_trader.config import ExperimentConfig
from evo_trader.data.loader import load_ohlcv_file
from evo_trader.evaluation.multi_pair import prepare_market_data
from evo_trader.evaluation.walk_forward import _policy_kernels, run_walk_forward
from evo_trader.optimizers.ga import GeneticAlgorithmOptimizer
from evo_trader.policies.candles import LOOKBACKS

root = Path(__file__).resolve().parent
data = Path(os.environ["DATA"])
pairs = ["EURUSD", "GBPUSD", "AUDUSD", "USDJPY", "USDCHF"]
original_tell = GeneticAlgorithmOptimizer.tell


def record_champion(self, solutions, fitness):
    original_tell(self, solutions, fitness)
    champions.append(self.center.copy())
    stats.append([np.max(fitness), np.median(fitness)])


def timestamp(year):
    return int(datetime(year, 1, 1, tzinfo=timezone.utc).timestamp())


def annual_slice(ds, year, wf):
    start, stop = np.searchsorted(ds.timestamps, [timestamp(year), timestamp(year + 1)])
    offset = wf.warmup_bars + wf.train_bars + wf.val_bars + 2 * wf.purge_bars
    assert start >= offset and stop - start > 1000
    wf.test_bars = wf.step_bars = int(stop - start - 2)
    return replace(
        ds,
        **{
            f.name: getattr(ds, f.name)[start - offset : stop]
            for f in fields(ds)
            if isinstance(getattr(ds, f.name), np.ndarray)
        },
    )


def replay(prepared, cfg, split, weights, factor):
    market = prepared
    ds = market.dataset
    costs = market.schedules
    policy = cfg.policy
    evaluate = _policy_kernels(
        None if policy.candle_lookback else market.n_market_features,
        policy.n_hidden,
        policy.deadband,
        policy.evolve_deadband,
    )[2]
    return evaluate(
        weights,
        market.market_features,
        ds.open,
        ds.close,
        market.atr14,
        market.vol_ratio,
        market.exec_log_ret,
        costs.base_order_cost * factor,
        costs.swap_long_bar,
        costs.swap_short_bar,
        costs.force_flat_mask,
        split.test_start,
        split.test_end - split.test_start,
        cfg.execution.slippage_rate * factor,
        True,
    )


def run_case(cfg, ds, path):
    start_time = time.monotonic()
    champions.clear()
    stats.clear()
    with patch.object(GeneticAlgorithmOptimizer, "tell", record_champion):
        result = run_walk_forward(ds, cfg, verbose=False)
    (fold,) = result.folds
    market = prepare_market_data(ds, cfg)
    opt = cfg.optimizer
    weights = np.array(champions).reshape(opt.n_seeds, opt.n_generations, -1)
    summary = {
        "buy_hold": result.total_buy_hold_log_ret,
        "val": fold.best_val_fitness,
        "first": int(ds.timestamps[fold.split.test_start]),
        "last": int(ds.timestamps[-1]),
    }
    arrays = {
        "champions": weights,
        "training": np.array(stats).reshape(*weights.shape[:2], 2),
        "ensemble": fold.ensemble_weights,
    }
    groups = {"ensemble": fold.ensemble_weights, "single": fold.ensemble_weights[:1]}
    for i, sequence in enumerate(weights):
        groups[f"initial{i}"] = sequence[:1]
        groups[f"final{i}"] = sequence[-1:]
    for name, bots in groups.items():
        curve, net, dd, trades = replay(market, cfg, fold.split, bots, 1.0)
        assert np.isfinite(curve).all() and np.isclose(curve.sum(), net)
        if name == "ensemble":
            np.testing.assert_allclose(curve, fold.ensemble_step_returns, atol=1e-14)
        if name == "single":
            assert np.isclose(net, fold.single_oos_log_ret)
        arrays[name + "_curve"] = curve
        summary[name] = dict(net=net, dd=dd, trades=trades)
        if name in ("ensemble", "single"):
            for factor in (0.0, 2.0):
                summary[name][f"cost{int(factor)}"] = replay(
                    market, cfg, fold.split, bots, factor
                )[1]
    summary["seconds"] = round(time.monotonic() - start_time, 2)
    np.savez_compressed(path.with_suffix(".npz"), **arrays)
    path.with_suffix(".tmp").write_text(json.dumps(summary, indent=2, allow_nan=False))
    path.with_suffix(".tmp").replace(path)
    print(
        datetime.now(timezone.utc).isoformat(),
        path.name,
        summary["seconds"],
        flush=True,
    )


if __name__ == "__main__":
    champions, stats = [], []
    mode = sys.argv[1]
    assert mode in ("dev", "check")
    out = root / mode
    out.mkdir(exist_ok=True)
    for year in [2009, 2010, 2011] if mode == "dev" else [2012, 2013]:
        for pair in pairs:
            cfg = ExperimentConfig.from_toml(root / "study.toml")
            cfg.data.seed += 1000 * (year - 2009)
            ds = annual_slice(
                load_ohlcv_file(
                    data / f"{pair}_H1.csv",
                    pip_size=0.01 if pair.endswith("JPY") else 0.0001,
                ),
                year,
                cfg.walk_forward,
            )
            for length in (0, *LOOKBACKS):
                path = out / f"{year}_{pair}_{length:03}.json"
                if path.exists():
                    continue
                cfg.policy = replace(
                    cfg.policy,
                    candle_lookback=length,
                    use_time_features=not length,
                    n_hidden=8 if length else 12,
                )
                run_case(cfg, ds, path)
