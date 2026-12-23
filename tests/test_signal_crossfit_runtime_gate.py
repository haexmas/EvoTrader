from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

import numpy as np

from experiments import signal_crossfit_runtime_gate as gate
from experiments import signal_crossfit_runtime_gate_reporting as reporting
from experiments.lowdim_threshold_prototype import Thresholds, decode_thresholds

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
ALWAYS_LONG = Thresholds(quiet_entry=0.5, active_entry=0.5, exit_score=0.1)


def _gate_positions(returns: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(returns)
    return gate._positions_with_gate(
        np.ones(n), np.ones(n), returns, np.zeros(n), ALWAYS_LONG, 0, n - 2, window
    )


class TestRuntimeGate(unittest.TestCase):
    def test_gate_uses_outcomes_through_two_decisions_back(self) -> None:
        returns = np.full(40, 0.01)
        returns[20] = -1.0
        held, gate_on = _gate_positions(returns, window=5)
        # The loss of decision 20 is visible from decision 22 until it leaves the window.
        np.testing.assert_array_equal(np.flatnonzero(~gate_on), np.arange(22, 27))
        np.testing.assert_array_equal(held, gate_on.astype(np.int8))

    def test_gate_stays_open_during_warm_up(self) -> None:
        _, gate_on = _gate_positions(np.full(40, -0.01), window=5)
        self.assertTrue(gate_on[:6].all())
        self.assertFalse(gate_on[6:].any())

    def test_net_metrics_charge_entry_exit_and_terminal_liquidation(self) -> None:
        held = np.array([0, 1, 0, -1], dtype=np.int8)
        metrics = gate._net_metrics(held, np.zeros(6), np.full(6, 0.001), 0, 4)
        self.assertEqual(metrics["turnover"], 4)
        self.assertEqual(metrics["entries"], 2)
        self.assertAlmostEqual(metrics["net_return"], -0.004)
        self.assertAlmostEqual(metrics["max_drawdown"], 0.004)

    def test_entry_cap_above_one_allows_a_flat_policy(self) -> None:
        self.assertAlmostEqual(decode_thresholds(np.full(3, 100.0), 1.05).quiet_entry, 1.05)
        for invalid in (0.59, 1.06, float("nan")):
            with self.assertRaises(ValueError):
                decode_thresholds(np.zeros(3), invalid)


class TestCrossfitStatistics(unittest.TestCase):
    def test_student_t_p_matches_tabulated_critical_value(self) -> None:
        sample = np.random.default_rng(3).normal(size=30)
        sample = (sample - sample.mean()) / sample.std(ddof=1)
        shifted = sample + gate.T_CRITICAL_95_DF_29 / np.sqrt(30)
        self.assertAlmostEqual(reporting._student_t_p_two_sided(list(shifted)), 0.05, places=8)

    def test_holm_adjustment_is_monotone_and_capped(self) -> None:
        items = [{"raw_t_p": p} for p in (0.04, 0.01, 0.03, 0.9)]
        reporting._holm_adjust(items)
        np.testing.assert_allclose([i["holm_t_p"] for i in items], [0.09, 0.04, 0.09, 0.9])


class TestCrossfitReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        path = EXPERIMENTS / "signal_crossfit_runtime_gate_result.json"
        cls.frozen = json.loads(path.read_text(encoding="utf-8"))

    def test_frozen_report_matches_frozen_result(self) -> None:
        report = EXPERIMENTS / "signal_crossfit_runtime_gate_report.md"
        self.assertEqual(
            reporting.render_report(self.frozen), report.read_text(encoding="utf-8")
        )

    def test_frozen_median_and_iqr_match_cluster_deltas(self) -> None:
        for item in self.frozen["primary_contrasts"]:
            median, iqr = reporting._median_iqr(item["cluster_deltas"])
            self.assertAlmostEqual(item["median_paired_delta"], median)
            np.testing.assert_allclose(item["iqr_paired_delta"], iqr)

    def test_report_follows_supplied_protocol_and_significance(self) -> None:
        result = copy.deepcopy(self.frozen)
        result["protocol"].update(generations=3, population=7, test_paths_per_cluster=5)
        for item in result["primary_contrasts"]:
            item["holm_t_p"] = 0.5
        report = reporting.render_report(result)
        self.assertIn("5 test paths per cluster. CMA-ES uses 3 generations × 7 candidates", report)
        self.assertNotIn("contrast passes", report)

    def test_signal_retention_wording_follows_the_delta_sign(self) -> None:
        self.assertIn("what the gate costs when", reporting.render_report(self.frozen))
        result = copy.deepcopy(self.frozen)
        for cell in result["cells"]:
            if cell["condition"] == "stationary" and cell["gate_mode"] != "off":
                for cluster in cell["clusters"]:
                    cluster["mean_net"] += 1.0
        self.assertIn("what the gate adds when", reporting.render_report(result))


if __name__ == "__main__":
    unittest.main()
