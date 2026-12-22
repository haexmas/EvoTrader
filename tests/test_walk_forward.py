from __future__ import annotations

import unittest
import numpy as np

from evo_trader.config import ExperimentConfig
from evo_trader.data.synthetic import generate_synthetic_forex_ohlcv
from evo_trader.evaluation.walk_forward import build_walk_forward_splits, run_walk_forward


class TestWalkForwardForexPipeline(unittest.TestCase):
    def test_walk_forward_splits_enforce_purge_and_non_overlapping_oos(self) -> None:
        splits = build_walk_forward_splits(
            n_bars=5_000,
            warmup_bars=100,
            train_bars=1_500,
            val_bars=500,
            test_bars=500,
            step_bars=500,
            purge_bars=80,
            episode_len=200,
        )
        self.assertGreaterEqual(len(splits), 3)
        for i, sp in enumerate(splits):
            self.assertGreaterEqual(sp.val_start - sp.train_end, 80)
            self.assertGreaterEqual(sp.test_start - sp.val_end, 80)
            self.assertLessEqual(sp.test_end, 5_000 - 2)
            if i > 0:
                self.assertEqual(sp.test_start, splits[i - 1].test_end)

    def test_forex_multi_pair_walk_forward_with_evolved_deadband(self) -> None:
        eurusd = generate_synthetic_forex_ohlcv(n_bars=2_400, seed=101, start_price=1.0850, symbol="EURUSD")
        gbpusd = generate_synthetic_forex_ohlcv(n_bars=2_400, seed=202, start_price=1.2650, symbol="GBPUSD")

        cfg = ExperimentConfig()
        cfg.policy.n_hidden = 8
        cfg.policy.use_time_features = True
        cfg.policy.evolve_deadband = True

        cfg.optimizer.pop_size = 12
        cfg.optimizer.n_generations = 6
        cfg.optimizer.n_seeds = 2
        cfg.optimizer.diagonal_gens = -1
        cfg.optimizer.stagnation_gens = 3

        cfg.walk_forward.warmup_bars = 80
        cfg.walk_forward.train_bars = 700
        cfg.walk_forward.val_bars = 250
        cfg.walk_forward.test_bars = 250
        cfg.walk_forward.step_bars = 250
        cfg.walk_forward.purge_bars = 60
        cfg.walk_forward.episode_len = 120
        cfg.walk_forward.episodes_per_gen = 4
        cfg.walk_forward.validation_anchor_eps = 4
        cfg.walk_forward.checkpoint_every = 2

        report = run_walk_forward(
            eurusd,
            cfg,
            extra_train_datasets=[gbpusd],
            verbose=False,
            capture_candidate_metrics=True,
        )
        self.assertGreaterEqual(len(report.folds), 2)
        self.assertEqual(len(report.chained_ensemble_returns), len(report.folds) * 250)
        self.assertTrue(bool(np.all(np.isfinite(report.chained_ensemble_returns))))
        self.assertGreater(sum(len(f.candidate_evaluations) for f in report.folds), 0)
        for fold in report.folds:
            self.assertGreater(fold.learned_deadband, 0.0)


if __name__ == "__main__":
    unittest.main()
