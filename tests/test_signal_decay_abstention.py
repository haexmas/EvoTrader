from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from experiments.signal_decay_abstention import _sign_test_two_sided, render_report

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"


class TestSignalDecayAbstention(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        path = EXPERIMENTS / "signal_decay_abstention_result.json"
        cls.frozen = json.loads(path.read_text(encoding="utf-8"))

    def test_frozen_report_matches_frozen_result(self) -> None:
        report = EXPERIMENTS / "signal_decay_abstention_report.md"
        self.assertEqual(render_report(self.frozen), report.read_text(encoding="utf-8"))

    def test_significant_contrast_drops_the_no_difference_statement(self) -> None:
        result = copy.deepcopy(self.frozen)
        result["primary_contrasts"][0]["holm_adjusted_p"] = 0.01
        report = render_report(result)
        self.assertNotIn("no detected consistent difference", report)
        self.assertIn("does not establish equivalence", report)

    def test_report_follows_supplied_protocol(self) -> None:
        result = copy.deepcopy(self.frozen)
        result["protocol"].update(generations=1, population=4, test_paths_per_cluster=2)
        self.assertIn(
            "2 held-out synthetic paths per cluster, CMA-ES 1 generations × 4 candidates",
            render_report(result),
        )

    def test_sign_test_ignores_ties_and_is_exact(self) -> None:
        self.assertEqual(_sign_test_two_sided([0.0, 0.0]), 1.0)
        self.assertAlmostEqual(_sign_test_two_sided([1.0] * 5 + [0.0]), 0.0625)


if __name__ == "__main__":
    unittest.main()
