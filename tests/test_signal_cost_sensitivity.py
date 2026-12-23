from __future__ import annotations

import unittest

from experiments.signal_cost_sensitivity import run_signal_cost_sensitivity


class TestSignalCostSensitivity(unittest.TestCase):
    def test_small_grid_emits_paired_cost_cells_and_cluster_intervals(self) -> None:
        result = run_signal_cost_sensitivity(
            seed=99,
            generations=1,
            train_seed_count=1,
            test_seed_count=2,
            pop_size=4,
            signal_strengths=(0.0,),
            cost_multipliers=(0.0, 1.0),
            scenarios=("trend",),
            n_bars=400,
            train_end=250,
        )

        self.assertEqual(len(result["cells"]), 2)
        self.assertEqual(result["cells"][0]["test_paths_per_cluster"], 2)
        for cell in result["cells"]:
            self.assertEqual(cell["training_clusters"], 1)
            self.assertEqual(len(cell["mean_paired_delta_net_ci95"]), 2)


if __name__ == "__main__":
    unittest.main()
