from __future__ import annotations

import math
import unittest
import numpy as np

from evo_trader._numba import njit
from evo_trader.engine.backtest import compute_open_to_open_returns, make_backtest_kernels
from evo_trader.features.technical import compute_stationary_market_features


class TestExecutionAccounting(unittest.TestCase):
    def test_flat_price_equity_equals_exact_transaction_costs_plus_swaps(self) -> None:
        n = 120
        flat = np.full(n, 1.1000, dtype=np.float64)
        vol = np.full(n, 1_000.0, dtype=np.float64)

        features_11, atr14, vol_ratio = compute_stationary_market_features(flat, flat, flat, vol)
        exec_ret = compute_open_to_open_returns(flat)

        @njit
        def cyclic_policy(w: np.ndarray, x_buf: np.ndarray, h_buf: np.ndarray, prev_pos: int) -> int:
            if prev_pos == 0:
                return 1
            if prev_pos == 1:
                return -1
            return 0

        sim_fn, _ = make_backtest_kernels(cyclic_policy, n_market_features=11, n_hidden=2)

        fee_rate = 0.0001
        slip_rate = 0.00005
        unit_cost = fee_rate + slip_rate * 1.0

        base_cost = np.full(n, fee_rate, dtype=np.float64)
        swap_long = np.zeros(n, dtype=np.float64)
        swap_short = np.zeros(n, dtype=np.float64)
        # Schritt 0 signalisiert bei idx=70 und wird bei open[71] ausgefuehrt.
        swap_long[71] = -0.0002
        force_flat = np.zeros(n, dtype=np.bool_)

        _, _, _, _, n_trades, equity, max_dd = sim_fn(
            np.zeros(4, dtype=np.float64),
            features_11,
            flat,
            flat,
            atr14,
            vol_ratio,
            exec_ret,
            base_cost,
            swap_long,
            swap_short,
            force_flat,
            70,
            6,
            slip_rate,
            0.75,
            0.5,
            0.005,
            0.015,
            25.0,
            0.06,
            0.25,
            30.0,
            12,
            2.0,
            False,
        )

        expected_equity = -8.0 * unit_cost - 0.0002
        self.assertEqual(int(n_trades), 4)
        self.assertTrue(math.isclose(equity, expected_equity, rel_tol=1e-12, abs_tol=1e-12))
        self.assertTrue(math.isclose(max_dd, -expected_equity, rel_tol=1e-12, abs_tol=1e-12))

    def test_next_open_execution_round_trip_pnl(self) -> None:
        n = 100
        open_p = np.linspace(1.0500, 1.1500, n, dtype=np.float64)
        close_p = open_p.copy()
        close_p[80] = 0.8500  # Manipulation von Close[80] darf Open[81]-Fill nicht verfälschen
        high_p = np.maximum(open_p, close_p) + 0.0020
        low_p = np.minimum(open_p, close_p) - 0.0020
        vol = np.full(n, 500.0, dtype=np.float64)

        features_11, atr14, vol_ratio = compute_stationary_market_features(
            high_p, low_p, close_p, vol
        )
        exec_ret = compute_open_to_open_returns(open_p)

        @njit
        def exact_roundtrip_policy(
            w: np.ndarray, x_buf: np.ndarray, h_buf: np.ndarray, prev_pos: int
        ) -> int:
            if prev_pos == 0:
                return 1
            # x_buf[12] ist hold_bars bei n_market_features=11
            if x_buf[12] > math.tanh(1.5 / 24.0):
                return 0
            return 1

        sim_fn, _ = make_backtest_kernels(exact_roundtrip_policy, n_market_features=11, n_hidden=2)
        fee_rate = 0.0001
        base_cost = np.full(n, fee_rate, dtype=np.float64)
        base_cost[80] = 0.0008
        base_cost[81] = 0.0001  # Entry fill at open[81]
        base_cost[82] = 0.0008
        base_cost[83] = 0.0002  # Exit fill at open[83]
        zeros = np.zeros(n, dtype=np.float64)
        no_flat = np.zeros(n, dtype=np.bool_)

        _, _, _, _, n_trades, equity, _ = sim_fn(
            np.ones(4, dtype=np.float64),
            features_11,
            open_p,
            close_p,
            atr14,
            vol_ratio,
            exec_ret,
            base_cost,
            zeros,
            zeros,
            no_flat,
            80,
            3,
            0.0,
            0.75,
            0.5,
            0.005,
            0.015,
            25.0,
            0.06,
            0.25,
            30.0,
            12,
            2.0,
            False,
        )

        expected_net = math.log(open_p[83] / open_p[81]) - 0.0001 - 0.0002
        self.assertEqual(int(n_trades), 1)
        self.assertTrue(math.isclose(equity, expected_net, rel_tol=1e-12, abs_tol=1e-12))


if __name__ == "__main__":
    unittest.main()
