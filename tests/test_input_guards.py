from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from evo_trader.cli import main
from evo_trader.config import DataConfig, ExecutionConfig
from evo_trader.data.loader import load_ohlcv_file, server_time_to_utc
from evo_trader.data.synthetic import generate_synthetic_forex_ohlcv
from evo_trader.engine.fx_costs import build_fx_execution_schedules
from evo_trader.evaluation.walk_forward_models import WalkForwardSplit
from evo_trader.evaluation.walk_forward_splits import _resolve_aux_train_end, build_walk_forward_splits


def _write_csv(path: Path, price: float, spread_column: str, spread: float) -> None:
    ts = pd.date_range("2024-01-01", periods=60, freq="h", tz="UTC")
    pd.DataFrame(
        {
            "timestamp": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "open": price,
            "high": price,
            "low": price,
            "close": price,
            "volume": 1.0,
            spread_column: spread,
        }
    ).to_csv(path, index=False)


def _epoch(text: str) -> int:
    return int(pd.Timestamp(text, tz="UTC").timestamp())


class TestInputGuards(unittest.TestCase):
    def test_cli_rejects_missing_config_instead_of_running_defaults(self) -> None:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as ctx:
            main(["--config", "configs/does_not_exist.toml"])
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("does_not_exist.toml", stderr.getvalue())

    def test_extra_pairs_use_their_own_pip_size(self) -> None:
        cfg = DataConfig(
            extra_train_paths=["GBPUSD.csv", "USDJPY.csv"], extra_train_pip_sizes=[0.0001, 0.01], point_size=0.00001
        )
        sources = cfg.extra_train_sources()
        self.assertEqual([pip for _, pip, _ in sources], [0.0001, 0.01])
        np.testing.assert_allclose([point for _, _, point in sources], [0.00001, 0.001])

        cfg.extra_train_pip_sizes = [0.01]
        with self.assertRaisesRegex(ValueError, "extra_train_pip_sizes"):
            cfg.extra_train_sources()

    def test_loader_rejects_eurusd_pip_size_for_usdjpy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for column, spread in (("spread_pips", 1.0), ("spread", 10.0)):
                path = Path(tmp) / "USDJPY_H1.csv"
                _write_csv(path, 150.0, column, spread)
                with self.assertRaisesRegex(ValueError, "USDJPY"):
                    load_ohlcv_file(path, pip_size=0.0001)
                dataset = load_ohlcv_file(path, pip_size=0.01)
                assert dataset.spread_cost is not None
                self.assertAlmostEqual(float(dataset.spread_cost[0]), 0.5 * 0.01 / 150.0)

    def test_server_time_is_converted_with_us_daylight_saving(self) -> None:
        # Broker-Mitternacht (NY+7) entspricht 17:00 New York: 22:00 UTC im Winter, 21:00 UTC im Sommer.
        # Am 2024-03-20 gilt US-Sommerzeit, aber noch keine europaeische.
        server = np.array([_epoch("2024-01-10"), _epoch("2024-03-20"), _epoch("2024-07-10")])
        expected = [_epoch("2024-01-09 22:00"), _epoch("2024-03-19 21:00"), _epoch("2024-07-09 21:00")]
        self.assertEqual(server_time_to_utc(server, "NY+7").tolist(), expected)
        self.assertEqual(server_time_to_utc(server, "Europe/Athens")[1], _epoch("2024-03-19 22:00"))
        self.assertIs(server_time_to_utc(server, "UTC"), server)

    def test_server_timezone_leaves_explicit_offsets_alone(self) -> None:
        naive = pd.date_range("2024-01-10 12:00", periods=60, freq="h")
        expected = _epoch("2024-01-10 10:00")
        stamps = {
            "naive": naive.strftime("%Y-%m-%dT%H:%M:%S"),
            "offset": naive.strftime("%Y-%m-%dT%H:%M:%S+02:00"),
            "compact offset": naive.strftime("%Y%m%dT%H%M%S+0200"),
            "compact naive": naive.strftime("%Y%m%d %H%M%S"),
            "zulu": (naive - pd.Timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bars.csv"

            def first_timestamp(values: list[str]) -> int:
                pd.DataFrame(
                    {"timestamp": values, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0}
                ).to_csv(path, index=False)
                return int(load_ohlcv_file(path, server_timezone="Europe/Athens").timestamps[0])

            for name, values in stamps.items():
                with self.subTest(name):
                    self.assertEqual(first_timestamp(list(values)), expected)
            with self.assertRaisesRegex(ValueError, "mischt"):
                first_timestamp([*stamps["naive"][:30], *stamps["offset"][30:]])

    def test_rollover_widens_constant_but_not_per_bar_spread(self) -> None:
        base = generate_synthetic_forex_ohlcv(n_bars=200, seed=3)
        spread = np.full(base.n_bars, 0.00004)
        cfg = ExecutionConfig(commission_rate=0.00001, rollover_spread_mult=2.5)
        hours = (base.timestamps // 3600) % 24
        rollover = (hours >= 21) & (hours < 23)
        self.assertTrue(rollover.any())

        per_bar = build_fx_execution_schedules(replace(base, spread_cost=spread), cfg).base_order_cost
        constant = build_fx_execution_schedules(
            replace(base, spread_cost=spread, spread_is_constant=True), cfg
        ).base_order_cost
        np.testing.assert_allclose(per_bar, 0.00005)
        np.testing.assert_allclose(constant[rollover], 0.00011)
        np.testing.assert_allclose(constant[~rollover], 0.00005)

    def test_overlapping_oos_windows_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "step_bars"):
            build_walk_forward_splits(5_000, 100, 1_500, 500, 500, 250, 80, 200)

    def test_aux_train_end_keeps_room_for_next_open(self) -> None:
        primary = generate_synthetic_forex_ohlcv(n_bars=1_200, seed=1)
        aux = replace(
            primary,
            **{name: getattr(primary, name)[:1_000] for name in ("timestamps", "open", "high", "low", "close", "volume")},
            spread_cost=None,
        )
        split = WalkForwardSplit(
            fold_id=0, train_start=100, train_end=1_100, val_start=1_110, val_end=1_150, test_start=1_160, test_end=1_190
        )
        self.assertEqual(_resolve_aux_train_end(primary, aux, split), 998)


if __name__ == "__main__":
    unittest.main()
