from __future__ import annotations

import math
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew


EULER_GAMMA = 0.5772156649015329


def aggregate_to_iso_weeks(dates: np.ndarray, daily_ret: np.ndarray) -> pd.Series:
    s = pd.Series(daily_ret, index=pd.DatetimeIndex(pd.to_datetime(dates)))
    return s.resample("W-FRI").apply(lambda x: float(np.prod(1.0 + x.to_numpy()) - 1.0) if len(x) else np.nan).dropna()


def compute_weekly_dsr(t_week: float, k_eff: int, wk_returns: np.ndarray) -> tuple[float, float]:
    k = max(2, int(k_eff))
    z0 = float(
        (1.0 - EULER_GAMMA) * norm.ppf(1.0 - 1.0 / k)
        + EULER_GAMMA * norm.ppf(1.0 - 1.0 / (k * math.e))
    )
    b = max(1, len(wk_returns))
    if b > 3 and float(np.std(wk_returns)) > 1e-12:
        g3 = float(skew(wk_returns, bias=False))
        g4 = float(kurtosis(wk_returns, fisher=False, bias=False))
    else:
        g3, g4 = 0.0, 3.0
    denom = math.sqrt(max(1e-6, 1.0 - g3 * t_week / math.sqrt(b) + (g4 - 1.0) / 4.0 * (t_week ** 2) / b))
    return z0, float(norm.cdf((t_week - z0) / denom))


def moving_block_bootstrap_ci(
    wk_series: np.ndarray,
    block_weeks: int = 2,
    replicates: int = 10_000,
    seed: int = 322026,
) -> tuple[float, float]:
    b = len(wk_series)
    if b < 4:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(b / block_weeks)
    starts = rng.integers(0, max(1, b - block_weeks + 1), size=(replicates, n_blocks))
    idx = np.concatenate([starts + k for k in range(block_weeks)], axis=1)[:, :b]
    means = wk_series[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)
