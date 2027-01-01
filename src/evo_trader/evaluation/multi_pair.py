from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from evo_trader.config import ExperimentConfig
from evo_trader.data.loader import OHLCVDataset
from evo_trader.engine.backtest import compute_open_to_open_returns
from evo_trader.engine.fx_costs import (
    FXExecutionSchedules,
    build_fx_execution_schedules,
)
from evo_trader.features.technical import build_market_feature_matrix
from evo_trader.policies.candles import candle_windows


@dataclass(frozen=True)
class PreparedMarketData:
    """Bündelt einen validierten Datensatz samt vorberechneter Features und FX-Kostenplaene."""

    dataset: OHLCVDataset
    market_features: np.ndarray
    atr14: np.ndarray
    vol_ratio: np.ndarray
    exec_log_ret: np.ndarray
    schedules: FXExecutionSchedules

    @property
    def n_market_features(self) -> int:
        return int(self.market_features.shape[1])


def prepare_market_data(dataset: OHLCVDataset, cfg: ExperimentConfig) -> PreparedMarketData:
    """Berechnet alle kausalen Features, Open-to-Open-Renditen und FX-Zeitplaene einmalig vor."""
    dataset.validate()
    mkt_feat, atr14, vol_ratio = build_market_feature_matrix(
        timestamps=dataset.timestamps,
        high=dataset.high,
        low=dataset.low,
        close=dataset.close,
        volume=dataset.volume,
        use_time_features=cfg.policy.use_time_features,
        has_utc_timestamps=dataset.has_utc_timestamps,
    )
    if cfg.policy.candle_lookback:
        # ATR bleibt für die modellierte Slippage im Simulator.
        mkt_feat = candle_windows(dataset, cfg.policy.candle_lookback, cfg.walk_forward.warmup_bars)
    exec_ret = compute_open_to_open_returns(dataset.open)
    schedules = build_fx_execution_schedules(dataset, cfg.execution)
    return PreparedMarketData(
        dataset=dataset,
        market_features=mkt_feat,
        atr14=atr14,
        vol_ratio=vol_ratio,
        exec_log_ret=exec_ret,
        schedules=schedules,
    )
