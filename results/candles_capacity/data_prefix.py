"""Read chronological development prefixes, never the project holdout."""

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
base = Path(os.environ["DATA"]).resolve().parent
pairs = ("EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "NZDUSD", "USDCAD", "USDCHF")


def extract(pair, tf, until):
    if until not in (2020, 2025):
        raise ValueError("invalid cutoff")
    folder = (
        base / "oanda_eurusd_2010_2026"
        if pair == "EURUSD"
        else base / "oanda_fx_g10_2010_2026" / pair
    )
    dest = root / "raw" / f"{pair}_{tf}_{until}.csv"
    with (folder / f"{pair}_{tf}.csv").open("rb") as src, dest.open("wb") as out:
        out.write(src.readline())
        for line in src:
            if int(line[:4]) >= until:
                break
            out.write(line)
    x = pd.read_csv(dest)
    stamps = pd.to_datetime(x.timestamp, utc=True)
    assert (
        stamps.dt.year.max() < until
        and stamps.is_monotonic_increasing
        and not stamps.duplicated().any()
    )
    assert np.isfinite(x[["open", "high", "low", "close", "spread_price"]].values).all()
    spread = 1e4 * x.spread_price / x.open
    print(
        pair,
        tf,
        len(x),
        stamps.iloc[0],
        stamps.iloc[-1],
        float((spread > 0).mean()),
        np.round(spread.quantile([0.5, 0.9, 0.99]).values, 2),
    )
    return f"{hashlib.sha256(dest.read_bytes()).hexdigest()}  {dest.name}"


if __name__ == "__main__":
    cutoff = int(sys.argv[1])
    if cutoff == 2025 and not (root / "raw" / "locked" / "manifest.json").is_file():
        raise ValueError("Lock selection first")
    hashes = [
        extract(pair, tf, cutoff)
        for pair in pairs
        if cutoff == 2020 or pair != "USDJPY"
        for tf in (["M15"] if pair == "USDCHF" else ["M15", "H1", "H4"])
    ]
    (root / f"prefix_{cutoff}.sha256").write_text("\n".join(hashes) + "\n")
