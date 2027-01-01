"""Read only the historical prefix before a regime test year."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import batch as b
from data_prefix import root


def read_prices_before(pair, tf, year):
    assert 2011 <= year <= 2025
    cutoff = 2020 if year <= 2020 else 2025
    source = root / "raw" / f"{pair}_{tf}_{cutoff}.csv"
    with TemporaryDirectory(prefix="evo-before-") as temp_dir:
        path = Path(temp_dir) / f"{pair}_{tf}_before_{year}.csv"
        with source.open() as src, path.open("w") as dst:
            dst.write(src.readline())
            for line in src:
                if int(line[:4]) >= year:
                    break
                dst.write(line)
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
        ds = replace(ds, spread_cost=cost, spread_is_constant=False)
    assert (ds.timestamps < b.timestamp(year)).all()
    return ds
