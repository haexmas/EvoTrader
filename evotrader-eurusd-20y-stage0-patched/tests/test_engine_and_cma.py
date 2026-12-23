from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
import numpy as np

from evotrader_fx20y.cma_models import (
    SimpleSepCMAES,
    allowed_mask_for_archetype,
    cma_candidate_fitness,
    decode_cma_genome,
)
from evotrader_fx20y.engine_h4atr import E0_H4_TRAIL, E1_H4_FIXED, run_engine_preflight
from evotrader_fx20y.pipeline_20y import build_eurusd_20y_store
from evotrader_fx20y.hypothetical_trade_labels import label_hypothetical_trade
from evotrader_fx20y.sandbox_walkforward import paired_random_side_returns
from evotrader_fx20y.stage0_sandbox import compute_feature_session_ic_matrix
from tests.test_dst_and_causality import create_synthetic_28pair_dir


class TestH4EngineAndCMAPatch(unittest.TestCase):
    def test_preflight_passes_on_strong_trend_and_checks_log_mirror_symmetry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_synthetic_28pair_dir(root, start="2012-01-02", hours=4_500)

            import pandas as pd

            eurusd_path = root / "EURUSD_HOUR_1.csv"
            eurusd = pd.read_csv(eurusd_path)
            trend = np.exp(np.linspace(0.0, 0.20, len(eurusd)))
            for column in ("O", "H", "L", "C"):
                eurusd[column] *= trend
            eurusd.to_csv(eurusd_path, index=False)

            store = build_eurusd_20y_store(root, end_exclusive_utc="2014-01-01T00:00:00Z")
            self.assertGreater(float(store.c[-1] / store.c[0]), 1.19)

            random_means = []
            for profile in (E0_H4_TRAIL, E1_H4_FIXED):
                with self.subTest(profile=profile.name):
                    result = run_engine_preflight(store, profile)
                    self.assertTrue(bool(result["pass"]))
                    random_means.append(float(result["random_mean_gross_ev_bps"]))
                    self.assertTrue(bool(result["future_feature_prefix_invariant"]))
                    self.assertLess(float(result["real_path_mirror_max_diff_bps"]), 1e-9)
            self.assertEqual(len(random_means), 2)
            self.assertTrue(all(np.isfinite(value) for value in random_means))

    def test_random_side_benchmark_is_the_exact_mean_of_long_and_short(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_synthetic_28pair_dir(root, start="2012-01-02", hours=2_000)
            store = build_eurusd_20y_store(root, end_exclusive_utc="2014-01-01T00:00:00Z")
            end = len(store.c)
            signals = np.array([500, 700, 900])

            gross, net = paired_random_side_returns(store, E1_H4_FIXED, signals, end)

            for i, signal in enumerate(signals):
                sides = [
                    label_hypothetical_trade(
                        int(signal), side, store.o, store.h, store.l, store.c, store.h4_atr14,
                        store.h4_vol_ratio, store.spread_side, store.calendar.friday_exit_mask,
                        store.calendar.swap_mult_bar, end, sl_mult=E1_H4_FIXED.sl_h4_atr,
                        tp_mult=E1_H4_FIXED.tp_h4_atr, use_trailing=E1_H4_FIXED.use_trailing,
                        trail_start_mult=E1_H4_FIXED.trail_start_h4_atr,
                        trail_dist_mult=E1_H4_FIXED.trail_dist_h4_atr,
                        max_hold_bars=E1_H4_FIXED.max_hold_bars,
                    )
                    for side in (1, -1)
                ]
                self.assertNotEqual(sides[0][2], sides[1][2])
                self.assertAlmostEqual(gross[i], (sides[0][2] + sides[1][2]) / 2)
                self.assertAlmostEqual(net[i], (sides[0][3] + sides[1][3]) / 2)

    def test_preflight_and_cma_active_trading_without_theta_escape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_synthetic_28pair_dir(root, start="2012-01-02", hours=4_200)
            store = build_eurusd_20y_store(root, end_exclusive_utc="2014-01-01T00:00:00Z")

            pf_trail = run_engine_preflight(store, E0_H4_TRAIL)
            pf_fixed = run_engine_preflight(store, E1_H4_FIXED)
            self.assertTrue(bool(pf_trail["pass"]))
            self.assertTrue(bool(pf_fixed["pass"]))

            # Feature-x-Session IC-Matrix laeuft sauber durch
            ic_df = compute_feature_session_ic_matrix(store, E0_H4_TRAIL, sample_stride=5)
            self.assertGreater(len(ic_df), 0)

            # Gepatchte CMA-ES-Fitness darf NICHT in 0 Trades (theta -> Clip-Wand) flüchten
            allow = allowed_mask_for_archetype("TWO_REGIME_GATE")
            opt = SimpleSepCMAES(dim=21, pop_size=16, sigma0=0.45, seed=123)
            s0, s1 = 300, len(store.c) - 100
            for _ in range(6):
                pop = opt.ask()
                fits = np.array([
                    cma_candidate_fitness(pop[i], store, allow, True, s0, s1, min_trades=20)
                    for i in range(16)
                ])
                opt.tell(fits)

            _, _, th_exp, th_rev, _, _, _ = decode_cma_genome(opt.mean, two_regime=True)
            self.assertGreater(th_exp, 0.20)
            self.assertLess(th_exp, 0.56)
            self.assertGreater(th_rev, 0.20)
            self.assertLess(th_rev, 0.56)
            # Beste Fitness muss deutlich ueber dem Null-Trade-Boden (-4.50) liegen
            best_fit = cma_candidate_fitness(opt.mean, store, allow, True, s0, s1, min_trades=20)
            self.assertGreater(best_fit, -3.5)


if __name__ == "__main__":
    unittest.main()
