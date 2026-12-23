from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from experiments.lowdim_threshold_prototype import (
    Thresholds,
    decode_thresholds,
    evaluate_thresholds,
    fit_regularized_direction_core,
    _fitness,
    threshold_positions,
)


class TestLowDimThresholdPrototype(unittest.TestCase):
    def test_decoded_thresholds_are_bounded_and_finite(self) -> None:
        thresholds = decode_thresholds(np.array([-100.0, 100.0, 0.0]))
        self.assertGreaterEqual(thresholds.quiet_entry, 0.08)
        self.assertLessEqual(thresholds.quiet_entry, 0.60)
        self.assertGreaterEqual(thresholds.active_entry, 0.08)
        self.assertLessEqual(thresholds.active_entry, 0.60)
        self.assertGreaterEqual(thresholds.exit_score, 0.02)
        self.assertLessEqual(thresholds.exit_score, 0.37)

    def test_regime_entry_and_exit_hysteresis_are_applied(self) -> None:
        score = np.array([0.55, 0.30, 0.10, -0.70, -0.10])
        regime = np.array([-1.0, -1.0, -1.0, 1.0, 1.0])
        positions = threshold_positions(
            score,
            regime,
            Thresholds(quiet_entry=0.50, active_entry=0.60, exit_score=0.20),
        )
        np.testing.assert_array_equal(positions, np.array([1, 1, 0, -1, 0], dtype=np.int8))

    def test_invalid_genome_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decode_thresholds(np.array([0.0, np.nan, 0.0]))

    def test_ridge_core_does_not_read_rows_after_training_cutoff(self) -> None:
        rng = np.random.default_rng(42)
        features = rng.normal(size=(300, 7))
        open_prices = np.exp(np.cumsum(rng.normal(0.0, 0.001, size=300)))
        weights_a, center_a, scale_a = fit_regularized_direction_core(features, open_prices, 220)

        changed_features = features.copy()
        changed_open = open_prices.copy()
        changed_features[220:] = rng.normal(100.0, 1.0, size=(80, 7))
        changed_open[220:] *= 10.0
        weights_b, center_b, scale_b = fit_regularized_direction_core(
            changed_features, changed_open, 220
        )

        np.testing.assert_allclose(weights_a, weights_b)
        np.testing.assert_allclose(center_a, center_b)
        self.assertAlmostEqual(scale_a, scale_b)

    def test_evaluation_charges_entry_and_terminal_close_costs(self) -> None:
        features = np.zeros((300, 7), dtype=np.float64)
        features[:, 0] = 1.0
        open_prices = np.ones(300, dtype=np.float64)
        one_side_cost = np.zeros(300, dtype=np.float64)
        one_side_cost[129] = 0.001
        one_side_cost[201] = 0.003

        metrics = evaluate_thresholds(
            np.full(3, -20.0),
            features,
            open_prices,
            one_side_cost,
            128,
            200,
            np.array([1.0, 0.0, 0.0]),
            np.zeros(3),
            0.1,
        )

        self.assertEqual(metrics["entries"], 1)
        self.assertEqual(metrics["turnover"], 2)
        self.assertAlmostEqual(float(metrics["net_return"]), -0.004)

    def test_training_fitness_does_not_read_targets_beyond_train_end(self) -> None:
        features = np.zeros((300, 7), dtype=np.float64)
        features[:, 0] = 1.0
        baseline_open = np.ones(300, dtype=np.float64)
        changed_open = baseline_open.copy()
        changed_open[200:] = 2.0
        dataset_a = SimpleNamespace(open=baseline_open, spread_cost=np.zeros(300))
        dataset_b = SimpleNamespace(open=changed_open, spread_cost=np.zeros(300))
        genes = np.full(3, -20.0)
        weights = np.array([1.0, 0.0, 0.0])
        center = np.zeros(3)

        fitness_a = _fitness(genes, features, dataset_a, 200, weights, center, 0.1)
        fitness_b = _fitness(genes, features, dataset_b, 200, weights, center, 0.1)

        self.assertAlmostEqual(fitness_a, fitness_b)


if __name__ == "__main__":
    unittest.main()
