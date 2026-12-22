from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
import numpy as np

from evo_trader.config import ExecutionConfig
from evo_trader.data.loader import load_ohlcv_file
from evo_trader.data.synthetic import generate_synthetic_forex_ohlcv
from evo_trader.engine.fx_costs import build_fx_execution_schedules
from evo_trader.features.technical import compute_stationary_market_features


class TestForexSpecifics(unittest.TestCase):
    def test_headerless_fwbg_csv_and_quality_spread_sidecar(self) -> None:
        """Loads the existing fwbg T,O,H,L,C,V format and its fixed P90 spread."""
        lines = []
        for i in range(60):
            timestamp = f"2024-01-{1 + i // 24:02d} {i % 24:02d}:00:00"
            open_price = 1.10000 + i * 0.00010
            close_price = open_price + 0.00005
            high_price = close_price + 0.00012
            low_price = open_price - 0.00008
            lines.append(
                f"{timestamp},{open_price:.5f},{high_price:.5f},{low_price:.5f},"
                f"{close_price:.5f},{400 + i}"
            )

        with tempfile.TemporaryDirectory() as tmp:
            fwbg_file = Path(tmp) / "EURUSD_HOUR_1.csv"
            fwbg_file.write_text("\n".join(lines), encoding="utf-8")
            fwbg_file.with_suffix(".quality.json").write_text(
                '{"spread_p90": 0.00012}', encoding="utf-8"
            )
            ds = load_ohlcv_file(fwbg_file, pip_size=0.0001)

        self.assertEqual(ds.n_bars, 60)
        self.assertTrue(ds.has_utc_timestamps)
        assert ds.spread_cost is not None
        expected = 0.5 * 0.00012 / ds.close[0]
        self.assertAlmostEqual(float(ds.spread_cost[0]), expected, places=12)

    def test_mt5_tab_separated_export_with_spread_and_tickvol(self) -> None:
        """Prueft den Import eines typischen MetaTrader-5-Exports (<DATE> <TIME> <TICKVOL> <SPREAD>)."""
        lines = ["<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\t<SPREAD>"]
        base = 1.08500
        for i in range(60):
            hh = i % 24
            dd = 2 + (i // 24)
            p_o = base + i * 0.00010
            p_c = p_o + 0.00005
            p_h = p_c + 0.00012
            p_l = p_o - 0.00008
            lines.append(
                f"2024.01.{dd:02d}\t{hh:02d}:00:00\t{p_o:.5f}\t{p_h:.5f}\t{p_l:.5f}\t{p_c:.5f}\t{420 + i}\t0\t12"
            )

        with tempfile.TemporaryDirectory() as tmp:
            mt5_file = Path(tmp) / "EURUSD_H1_MT5.csv"
            mt5_file.write_text("\n".join(lines), encoding="utf-8")
            ds = load_ohlcv_file(mt5_file, pip_size=0.0001)

        self.assertEqual(ds.n_bars, 60)
        self.assertTrue(ds.has_utc_timestamps)
        self.assertIsNotNone(ds.spread_cost)
        assert ds.spread_cost is not None
        expected_first = 0.5 * (12.0 * 0.00001) / ds.close[0]
        self.assertAlmostEqual(float(ds.spread_cost[0]), expected_first, places=10)

    def test_zero_volume_forex_feed_degrades_cleanly_without_nan(self) -> None:
        """Manche kostenlosen FX-Historien enthalten volume=0; kein Feature darf NaN werden."""
        ds = generate_synthetic_forex_ohlcv(n_bars=200, seed=3)
        zero_vol = np.zeros(ds.n_bars, dtype=np.float64)
        feat_11, atr14, vr = compute_stationary_market_features(ds.high, ds.low, ds.close, zero_vol)

        self.assertTrue(bool(np.all(np.isfinite(feat_11))))
        np.testing.assert_array_equal(feat_11[:, 9], np.zeros(ds.n_bars))
        np.testing.assert_array_equal(feat_11[:, 10], np.zeros(ds.n_bars))

    def test_friday_flatten_and_wednesday_triple_swap_schedules(self) -> None:
        ds = generate_synthetic_forex_ohlcv(n_bars=300, seed=21)
        cfg = ExecutionConfig(
            use_dataset_spread=False,
            fee_rate=0.00007,
            rollover_start_hour_utc=21,
            rollover_end_hour_utc=23,
            rollover_spread_mult=2.5,
            swap_hour_utc=22,
            swap_long_daily=-0.00002,
            swap_short_daily=0.00001,
            triple_swap_weekday=2,
            flatten_friday_hour_utc=20,
        )
        sched = build_fx_execution_schedules(ds, cfg)

        self.assertTrue(bool(np.any(sched.force_flat_mask)))
        self.assertTrue(bool(np.any(np.isclose(sched.base_order_cost, 0.00007 * 2.5))))
        self.assertTrue(bool(np.any(np.isclose(sched.swap_long_bar, -0.00006))))

    def test_dataset_spread_adds_configured_per_order_commission(self) -> None:
        ds = generate_synthetic_forex_ohlcv(n_bars=300, seed=22)
        cfg = ExecutionConfig(
            use_dataset_spread=True,
            commission_rate=0.00003,
        )

        sched = build_fx_execution_schedules(ds, cfg)

        assert ds.spread_cost is not None
        np.testing.assert_allclose(
            sched.base_order_cost,
            ds.spread_cost + cfg.commission_rate,
            rtol=0.0,
            atol=1e-14,
        )


if __name__ == "__main__":
    unittest.main()
