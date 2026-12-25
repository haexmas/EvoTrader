import unittest

import numpy as np

from evo_trader.evaluation.cost_aware import (
    TradingRule,
    cost_aware_weights,
    net_period_returns,
    shuffle_outcomes,
    walk_forward_ridge,
)
from evo_trader.perp_pilot.statistics import permutation_p_value

SETTINGS = {"first_test": 100, "refit_every": 25, "horizon": 2}


def market(slope: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """200 periods, 40 assets, three features; only the first one moves the outcome."""
    rng = np.random.default_rng(seed)
    features = rng.normal(0.0, 0.02, (200, 40, 3))
    return features, slope * features[:, :, 0] + rng.normal(0.0, 0.02, (200, 40))


class RidgeTests(unittest.TestCase):
    def test_forecast_is_in_the_units_of_the_outcome(self) -> None:
        features, outcome = market(slope=-0.5)
        forecast = walk_forward_ridge(features, outcome, **SETTINGS)
        self.assertTrue(np.isnan(forecast[:100]).all())
        slope = np.polyfit(features[100:, :, 0].ravel(), forecast[100:].ravel(), 1)[0]
        self.assertAlmostEqual(slope, -0.5, delta=0.05)

    def test_outcomes_not_known_at_the_refit_are_ignored(self) -> None:
        features, outcome = market(slope=-0.5)
        forecast = walk_forward_ridge(features, outcome, **SETTINGS)
        future = outcome.copy()
        future[99:] = 1.0  # known at period 101 at the earliest
        changed = walk_forward_ridge(features, future, **SETTINGS)
        np.testing.assert_array_equal(changed[100:125], forecast[100:125])
        self.assertFalse(np.allclose(changed[125:], forecast[125:]))
        latest_known = outcome.copy()
        latest_known[98] = 1.0  # known exactly at the refit
        changed = walk_forward_ridge(features, latest_known, **SETTINGS)
        self.assertFalse(np.allclose(changed[100:125], forecast[100:125]))

    def test_missing_asset_has_no_forecast(self) -> None:
        features, outcome = market(slope=-0.5)
        features[150, 7] = np.nan
        forecast = walk_forward_ridge(features, outcome, **SETTINGS)
        self.assertTrue(np.isnan(forecast[150, 7]))
        self.assertEqual(np.isnan(forecast[100:]).sum(), 1)

    def test_constant_feature_has_no_weight(self) -> None:
        features, outcome = market(slope=-0.5)
        expected = walk_forward_ridge(features[:, :, :2], outcome, **SETTINGS)
        for constant in (0.0, 0.1, 1.0):  # 0.1 has a computed deviation of about 3e-17
            with self.subTest(constant):
                features[:, :, 2] = constant
                forecast = walk_forward_ridge(features, outcome, **SETTINGS)
                np.testing.assert_allclose(forecast, expected, rtol=0.0, atol=1e-12)

    def test_rejects_unusable_input(self) -> None:
        features, outcome = market(slope=0.0)
        for change in ({"first_test": 1}, {"first_test": 200}, {"horizon": 0}, {"penalty": 0.0}):
            with self.subTest(change), self.assertRaises(ValueError):
                walk_forward_ridge(features, outcome, **(SETTINGS | change))
        with self.assertRaises(ValueError):
            walk_forward_ridge(features, outcome[:, :-1], **SETTINGS)
        with self.assertRaises(ValueError):
            walk_forward_ridge(features, np.full_like(outcome, np.nan), **SETTINGS)


class WeightTests(unittest.TestCase):
    rule = TradingRule(enter_long=0.01, enter_short=0.02, full_size=2)

    def test_thresholds_cover_round_trip_borrow_and_margin(self) -> None:
        rule = TradingRule.from_costs(0.001, 0.004, 0.003, full_size=5)
        self.assertAlmostEqual(rule.enter_long, 0.005)
        self.assertAlmostEqual(rule.enter_short, 0.009)

    def test_forecasts_below_cost_are_not_traded(self) -> None:
        self.assertFalse(cost_aware_weights(np.array([[0.009, 0.005, -0.019]]), self.rule).any())

    def test_position_is_kept_until_the_sign_changes_or_the_asset_drops_out(self) -> None:
        forecast = np.array([[0.02, 0.02, -0.03], [0.001, np.nan, -0.001], [-0.001, 0.02, -0.001]])
        weights = cost_aware_weights(forecast, self.rule)
        np.testing.assert_allclose(
            weights, [[0.25, 0.25, -0.5], [0.5, 0.0, -0.5], [0.0, 0.5, -0.5]]
        )

    def test_exposure_is_balanced_and_never_above_one(self) -> None:
        weights = cost_aware_weights(np.random.default_rng(0).normal(0, 0.03, (50, 30)), self.rule)
        np.testing.assert_allclose(weights.sum(axis=1), 0.0, atol=1e-12)
        self.assertLessEqual(np.abs(weights).sum(axis=1).max(), 2.0 + 1e-12)

    def test_one_sided_market_stays_in_cash(self) -> None:
        self.assertFalse(cost_aware_weights(np.array([[0.05, 0.05, 0.05]]), self.rule).any())

    def test_rejects_invalid_rule(self) -> None:
        for arguments in ((-0.01, 0.01, 5), (0.01, float("nan"), 5), (0.01, 0.01, 0)):
            with self.subTest(arguments), self.assertRaises(ValueError):
                TradingRule(*arguments)
        with self.assertRaises(ValueError):
            TradingRule.from_costs(-0.001, 0.0, 0.01, full_size=5)


class AccountingTests(unittest.TestCase):
    def test_hand_calculated_periods(self) -> None:
        weights = np.array([[0.5, -0.5], [0.5, -0.5]])
        returns = np.array([[0.10, 0.02], [0.0, 0.0]])
        net = net_period_returns(weights, returns, cost_per_side=0.01, borrow_per_period=0.002)
        # Enter 1.0; then 0.55 -> 0.50 and -0.51 -> -0.50 are traded back and 1.0 is closed at the end.
        np.testing.assert_allclose(net, [0.05 - 0.01 - 0.01 - 0.001, -0.01 * (0.06 + 1.0) - 0.001])

    def test_missing_return_matters_only_for_held_assets(self) -> None:
        returns = np.array([[0.1, 0.0, np.nan]])
        self.assertAlmostEqual(
            net_period_returns(np.array([[0.5, -0.5, 0.0]]), returns, 0.0)[0], 0.05
        )
        with self.assertRaises(ValueError):
            net_period_returns(np.array([[0.5, 0.0, -0.5]]), returns, 0.0)

    def test_rejects_costs_that_would_pay_and_missing_weights(self) -> None:
        weights, returns = np.array([[0.5, -0.5]]), np.zeros((1, 2))
        for costs in ((-0.01, 0.0), (0.01, -0.01), (float("nan"), 0.0)):
            with self.subTest(costs), self.assertRaises(ValueError):
                net_period_returns(weights, returns, *costs)
        with self.assertRaises(ValueError):
            net_period_returns(np.array([[np.nan, -0.5]]), returns, 0.01)


class EndToEndTests(unittest.TestCase):
    def test_planted_signal_pays_and_shuffled_targets_do_not(self) -> None:
        features, outcome = market(slope=-0.5)
        rule = TradingRule.from_costs(0.002, 0.0, 0.002, full_size=5)

        def total(target: np.ndarray) -> float:
            forecast = walk_forward_ridge(features, target, **SETTINGS)
            weights = cost_aware_weights(forecast[100:], rule)
            return float(net_period_returns(weights, outcome[100:], 0.002).sum())

        observed = total(outcome)
        rng = np.random.default_rng(1)
        shuffled = np.array([total(shuffle_outcomes(outcome, rng)) for _ in range(19)])
        self.assertGreater(observed, 0.5)
        self.assertAlmostEqual(permutation_p_value(observed, shuffled), 1 / 20)
        self.assertLess(np.abs(shuffled).max(), 0.1 * observed)

    def test_shuffle_keeps_values_and_gaps_of_every_period(self) -> None:
        outcome = np.random.default_rng(0).normal(size=(5, 8))
        outcome[2, 3] = np.nan
        shuffled = shuffle_outcomes(outcome, np.random.default_rng(1))
        np.testing.assert_array_equal(np.sort(shuffled, axis=1), np.sort(outcome, axis=1))
        self.assertTrue(np.isnan(shuffled[2, 3]))
        self.assertFalse(np.array_equal(shuffled[0], outcome[0]))


if __name__ == "__main__":
    unittest.main()
