"""Invented daily bars for technical checks; they contain no market data."""

from __future__ import annotations

import numpy as np

from evo_trader.perp_pilot.daily import BTC_SYMBOL, DailyBars
from evo_trader.perp_pilot.panel import LAST_TEST_WEEK

_FIRST_DAY = np.datetime64("2020-08-01")


def synthetic_bars(
    seed: int, n_contracts: int = 130, last_week: np.datetime64 = LAST_TEST_WEEK
) -> DailyBars:
    """Random walks with staggered listings, frozen halts after delisting and one-day gaps."""
    rng = np.random.default_rng(seed)
    dates = np.arange(_FIRST_DAY, last_week + np.timedelta64(7, "D"))
    n_days = len(dates)
    shape = (n_days, n_contracts)
    symbols = (BTC_SYMBOL, *(f"SYN{index:03d}USDT" for index in range(1, n_contracts)))

    market = 0.03 * rng.standard_t(5, n_days) / np.sqrt(5 / 3)
    beta = np.concatenate([[1.0], rng.uniform(0.5, 1.6, n_contracts - 1)])
    volatility = np.concatenate([[0.0], rng.uniform(0.02, 0.07, n_contracts - 1)])
    noise = volatility * rng.standard_t(4, shape) / np.sqrt(2)
    close = 100.0 * np.exp(np.cumsum(np.clip(market[:, None] * beta + noise, -0.6, 0.6), axis=0))
    level = rng.normal(np.log(3e7), 1.0, n_contracts)
    volume = np.exp(level + rng.normal(0.0, 0.5, shape)) / close
    funding = rng.normal(0.0003, 0.0006, shape)

    volume[rng.random(shape) < 0.0005] = 0.0
    listed = np.concatenate(
        [np.zeros(70, dtype=np.int64), rng.integers(0, n_days - 200, n_contracts - 70)]
    )
    for contract in range(1, n_contracts):
        volume[: listed[contract], contract] = 0.0
    for contract in rng.choice(np.arange(70, n_contracts), size=n_contracts // 8, replace=False):
        halt = int(rng.integers(listed[contract] + 120, n_days))
        volume[halt:, contract] = 0.0
        close[halt:, contract] = close[halt - 1, contract]
    return DailyBars(dates, symbols, close, volume, funding)
