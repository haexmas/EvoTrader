"""One fixed market universe and cost model for this study."""

from dataclasses import fields, replace

import batch as b
import numpy as np
import pandas as pd
from data_prefix import root

markets = ["EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDCAD"]
timeframes = {"M15": 4.0, "H1": 1.0, "H4": 0.25}
lookbacks = (512, 256, 64, 32, 128)


def configuration(tf, length, minimum=4, seed=220107):
    cfg = b.ExperimentConfig.from_toml(b.root / "study.toml")
    cfg.policy.candle_lookback = length
    cfg.data.seed = seed
    cfg.execution = replace(
        cfg.execution,
        use_dataset_spread=True,
        commission_rate=0.0,
        slippage_rate=0.0,
        rollover_start_hour_utc=-1,
        swap_hour_utc=20 if tf == "H4" else 22,
        swap_long_daily=-0.00002,
        swap_short_daily=-0.00002,
    )
    cfg.fitness.n_min = minimum
    units = timeframes[tf]
    cfg.fitness.tau_free /= units
    cfg.fitness.lambda_l1 *= units
    cfg.fitness.lambda_turn *= units**2
    wf = cfg.walk_forward
    wf.episode_len = {"M15": 1024, "H1": 512, "H4": 192}[tf]
    wf.purge_bars = int(128 * units)
    return cfg


def subset(ds, start, stop):
    return replace(
        ds,
        **{
            f.name: getattr(ds, f.name)[start:stop]
            for f in fields(ds)
            if isinstance(getattr(ds, f.name), np.ndarray)
        },
    )


def read_prices(pair, tf, until=2020):
    assert until in (2020, 2025)
    path = root / "raw" / f"{pair}_{tf}_{until}.csv"
    ds = b.load_ohlcv_file(path, pip_size=0.0001, point_size=0.00001)
    x = pd.read_csv(path, usecols=["timestamp", "spread_price", "open"])
    assert len(x) == ds.n_bars
    assert np.array_equal(
        pd.to_datetime(x.timestamp, utc=True)
        .astype("datetime64[s, UTC]")
        .astype("int64"),
        ds.timestamps,
    )
    assert np.allclose(x.open, ds.open, rtol=0, atol=1e-12)
    hours = (ds.timestamps // 3600) % 24
    floor = np.where((hours >= 21) & (hours < 23), 0.00025, 0.0001)
    cost = np.maximum(floor, 0.5 * x.spread_price.to_numpy() / ds.open + 0.00003)
    assert np.isfinite(cost).all()
    return replace(ds, spread_cost=cost, spread_is_constant=False)


def annual(ds, year, context=512):
    a, z = np.searchsorted(ds.timestamps, [b.timestamp(year), b.timestamp(year + 1)])
    assert a >= context and z - a > 1000
    return subset(ds, a - context, z)


def training(ds, cfg, year=2019):
    wf = cfg.walk_forward
    start, val, test, z = np.searchsorted(
        ds.timestamps,
        [
            b.timestamp(2014),
            b.timestamp(year - 1),
            b.timestamp(year),
            b.timestamp(year + 1),
        ],
    )
    wf.train_bars = int(val - start - wf.warmup_bars - wf.purge_bars)
    wf.val_bars = int(test - val - wf.purge_bars)
    wf.test_bars = wf.step_bars = int(z - test - 2)
    assert wf.train_bars > wf.episode_len and wf.val_bars > wf.episode_len
    return subset(ds, start, z)
