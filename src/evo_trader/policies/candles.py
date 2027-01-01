"""Zeitlich geteilte 1D-Filter vor dem bestehenden Entscheidungsnetz."""

from collections.abc import Callable

import numpy as np

from evo_trader._numba import njit
from evo_trader.config import PolicyConfig
from evo_trader.data.loader import OHLCVDataset
from evo_trader.policies.mlp import build_mlp_param_scales, make_mlp_policy

LOOKBACKS = (32, 64, 128, 256, 512)
_FILTERS = 4
_WIDTH = 4 * 4  # vier Kerzen mit je OHLC


def candle_windows(data: OHLCVDataset, length: int, warmup: int) -> np.ndarray:
    """Zeile t endet mit Close[t]. Nur Zeilen ab warmup sind handelbar."""
    if type(length) is not int or length not in LOOKBACKS:
        raise ValueError(f"candle_lookback muss in {LOOKBACKS} liegen.")
    if warmup < length - 1 or data.n_bars < length:
        raise ValueError("Zu wenige Kerzen oder warmup_bars für candle_lookback.")
    prices = np.column_stack((data.open, data.high, data.low, data.close))
    padded = np.pad(prices, ((length - 1, 0), (0, 0)), mode="edge")
    return np.lib.stride_tricks.sliding_window_view(padded.ravel(), length * 4)[::4]


def make_candle_policy(cfg: PolicyConfig) -> tuple[Callable, np.ndarray]:
    """Alle Rückblicke teilen die gleiche Genomgröße und dieselbe Aktionslogik."""
    features = 2 * _FILTERS
    head = make_mlp_policy(features, cfg.n_hidden, cfg.deadband, cfg.evolve_deadband)
    offset = _FILTERS * _WIDTH
    scales = np.concatenate(
        (
            np.full(offset, 1 / np.sqrt(_WIDTH)),
            build_mlp_param_scales(features, cfg.n_hidden, cfg.evolve_deadband),
        )
    )

    @njit
    def select_action(
        w: np.ndarray, x: np.ndarray, hidden: np.ndarray, prev: int
    ) -> int:
        end = len(x) - 3
        close = x[end - 1]
        low = high = close
        for i in range(0, end, 4):
            high = max(high, x[i + 1])
            low = min(low, x[i + 2])
        scale = 1.0 / (high - low) if high > low else 0.0
        inputs = np.empty(features + 3)
        for f in range(_FILTERS):
            total = 0.0
            value = 0.0
            for start in range(0, end - _WIDTH + 1, 4):
                value = 0.0
                for j in range(_WIDTH):
                    value += w[f * _WIDTH + j] * (x[start + j] - close)
                value = max(0.0, value * scale)
                total += value
            inputs[2 * f] = total / ((end - _WIDTH) // 4 + 1)
            inputs[2 * f + 1] = value
        inputs[features:] = x[end:]
        return head(w[offset:], inputs, hidden, prev)

    return select_action, scales
