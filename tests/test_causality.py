from __future__ import annotations

import unittest
import numpy as np

from evo_trader.config import ExecutionConfig
from evo_trader.data.synthetic import generate_synthetic_forex_ohlcv
from evo_trader.engine.fx_costs import build_fx_execution_schedules
from evo_trader.features.technical import build_market_feature_matrix


class TestFeatureAndScheduleCausality(unittest.TestCase):
    def test_forex_features_and_schedules_have_zero_lookahead(self) -> None:
        ds = generate_synthetic_forex_ohlcv(n_bars=480, seed=11)
        exec_cfg = ExecutionConfig()

        feat_orig, atr_orig, vr_orig = build_market_feature_matrix(
            ds.timestamps, ds.high, ds.low, ds.close, ds.volume,
            use_time_features=True, has_utc_timestamps=True,
        )
        sched_orig = build_fx_execution_schedules(ds, exec_cfg)

        shock_idx = 270
        h_shock = ds.high.copy()
        l_shock = ds.low.copy()
        c_shock = ds.close.copy()
        v_shock = ds.volume.copy()
        sp_shock = ds.spread_cost.copy() if ds.spread_cost is not None else None

        h_shock[shock_idx:] *= 0.40
        l_shock[shock_idx:] *= 0.40
        c_shock[shock_idx:] *= 0.40
        v_shock[shock_idx:] *= 40.0
        if sp_shock is not None:
            sp_shock[shock_idx:] *= 15.0

        ds_shock = type(ds)(
            timestamps=ds.timestamps,
            open=ds.open,
            high=h_shock,
            low=l_shock,
            close=c_shock,
            volume=v_shock,
            spread_cost=sp_shock,
            has_utc_timestamps=True,
            symbol=ds.symbol,
        )

        feat_shock, atr_shock, vr_shock = build_market_feature_matrix(
            ds_shock.timestamps, ds_shock.high, ds_shock.low, ds_shock.close, ds_shock.volume,
            use_time_features=True, has_utc_timestamps=True,
        )
        sched_shock = build_fx_execution_schedules(ds_shock, exec_cfg)

        np.testing.assert_array_equal(feat_orig[:shock_idx], feat_shock[:shock_idx])
        np.testing.assert_array_equal(atr_orig[:shock_idx], atr_shock[:shock_idx])
        np.testing.assert_array_equal(vr_orig[:shock_idx], vr_shock[:shock_idx])
        np.testing.assert_array_equal(
            sched_orig.base_order_cost[:shock_idx], sched_shock.base_order_cost[:shock_idx]
        )

        self.assertEqual(feat_orig.shape[1], 13)
        self.assertTrue(bool(np.all(np.isfinite(feat_orig))))
        self.assertTrue(bool(np.all(feat_orig >= -1.0) and np.all(feat_orig <= 1.0)))


if __name__ == "__main__":
    unittest.main()
