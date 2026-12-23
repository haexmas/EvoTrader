from __future__ import annotations

import unittest

import numpy as np

from experiments.signal_recovery_benchmark import (
    DIRECTION_INDICES,
    SCENARIOS,
    _generate_recovery_path,
)
from experiments.lowdim_threshold_prototype import fit_regularized_direction_core


class TestSignalRecoveryBenchmark(unittest.TestCase):
    def test_controlled_paths_are_deterministic_and_valid(self) -> None:
        for scenario in SCENARIOS:
            with self.subTest(scenario=scenario):
                first = _generate_recovery_path(scenario, seed=71, n_bars=500)
                second = _generate_recovery_path(scenario, seed=71, n_bars=500)
                first.dataset.validate()
                self.assertEqual(first.dataset.n_bars, 500)
                np.testing.assert_array_equal(first.dataset.close, second.dataset.close)
                np.testing.assert_array_equal(first.features, second.features)
                self.assertEqual(first.active_regime.shape, (500,))

    def test_volatility_gate_has_alternating_active_and_inactive_blocks(self) -> None:
        path = _generate_recovery_path("volatility_gated", seed=9, n_bars=800)
        self.assertTrue(bool(np.any(path.active_regime)))
        self.assertTrue(bool(np.any(~path.active_regime)))
        self.assertFalse(bool(np.array_equal(path.active_regime, np.ones(800, dtype=bool))))

    def test_four_feature_ridge_core_stays_inside_training_cutoff(self) -> None:
        path = _generate_recovery_path("trend", seed=123, n_bars=600)
        weights_a, center_a, scale_a = fit_regularized_direction_core(
            path.features, path.dataset.open, 400, direction_indices=DIRECTION_INDICES
        )
        features_b = path.features.copy()
        open_b = path.dataset.open.copy()
        features_b[400:] = 999.0
        open_b[400:] *= 3.0
        weights_b, center_b, scale_b = fit_regularized_direction_core(
            features_b, open_b, 400, direction_indices=DIRECTION_INDICES
        )
        np.testing.assert_allclose(weights_a, weights_b)
        np.testing.assert_allclose(center_a, center_b)
        self.assertAlmostEqual(scale_a, scale_b)


if __name__ == "__main__":
    unittest.main()
