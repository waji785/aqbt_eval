import math
import unittest

import numpy as np

from aqbt_eval.costs import (
    breakeven_cost,
    capacity_for_cost,
    capacity_report,
    compound_return,
    cost_sensitivity,
    estimate_round_trip_cost_bps,
    turnover_summary,
)


class CostTests(unittest.TestCase):
    def test_compound_return(self):
        self.assertAlmostEqual(compound_return([0.10, -0.05]), 1.10 * 0.95 - 1, places=12)
        self.assertEqual(compound_return([]), 0.0)
        self.assertAlmostEqual(
            compound_return([0.10, float("nan"), -0.05]),
            1.10 * 0.95 - 1,
            places=12,
        )

    def test_cost_sensitivity_and_breakeven(self):
        strat = np.array([0.02, 0.01])
        bm = np.array([0.01, 0.01])
        turn = np.array([1.0, 1.0])
        table = cost_sensitivity(strat, bm, turn, [0.0, 0.01])
        gross_s = 1.02 * 1.01 - 1
        gross_b = 1.01 * 1.01 - 1
        self.assertAlmostEqual(table[0]["gross_excess"], gross_s - gross_b, places=12)
        self.assertAlmostEqual(table[0]["net_excess"], gross_s - gross_b, places=12)
        net = (1.02 - 0.01) * (1.01 - 0.01) - 1
        self.assertAlmostEqual(table[1]["net_excess"], net - gross_b, places=12)
        self.assertAlmostEqual(table[1]["cost_drag"], gross_s - net, places=12)
        self.assertAlmostEqual(table[1]["mean_period_cost"], 0.01, places=12)
        # scalar turnover is accepted
        scalar_table = cost_sensitivity(strat, bm, 1.0, [0.01])
        self.assertAlmostEqual(scalar_table[0]["net_excess"], table[1]["net_excess"], places=12)
        be = breakeven_cost(strat, bm, turn)
        self.assertIsNotNone(be)
        self.assertGreater(be, 0.0)
        self.assertLess(be, 0.02)
        net_at_be = compound_return(strat - turn * be) - compound_return(bm)
        self.assertAlmostEqual(net_at_be, 0.0, places=8)
        self.assertIsNone(breakeven_cost([0.0, 0.0], [0.01, 0.01], turn))
        self.assertIsNone(breakeven_cost(strat, bm, [0.0, 0.0]))
        with self.assertRaises(ValueError):
            cost_sensitivity(strat, bm, [1.0], [0.01])
        with self.assertRaises(ValueError):
            cost_sensitivity(strat, bm, [-1.0, 1.0], [0.01])

    def test_cost_sensitivity_with_nans(self):
        strat = np.array([0.02, np.nan, 0.01])
        bm = np.array([0.01, 0.01, 0.01])
        turn = np.array([1.0, 1.0, 1.0])
        table = cost_sensitivity(strat, bm, turn, [0.0])
        expected = compound_return([0.02, 0.01]) - compound_return([0.01, 0.01])
        self.assertAlmostEqual(table[0]["gross_excess"], expected, places=12)
        with self.assertRaises(ValueError):
            cost_sensitivity([np.nan], [0.01], [1.0], [0.01])

    def test_turnover_summary(self):
        s = turnover_summary([0.5, 1.0, 1.5, 2.0], periods_per_year=12)
        self.assertEqual(s["n_periods"], 4)
        self.assertAlmostEqual(s["mean"], 1.25)
        self.assertAlmostEqual(s["median"], 1.25)
        self.assertAlmostEqual(s["p25"], 0.875)
        self.assertAlmostEqual(s["p75"], 1.625)
        self.assertAlmostEqual(s["max"], 2.0)
        self.assertAlmostEqual(s["annualized_one_way"], 15.0)
        self.assertAlmostEqual(s["annualized_round_trip"], 30.0)
        with self.assertRaises(ValueError):
            turnover_summary([])
        with self.assertRaises(ValueError):
            turnover_summary([1.0, -0.1])

    def test_impact_model_and_capacity_inverse(self):
        dv, adv, trade = 0.03, 1e8, 1e7
        expected_side = 5.0 + 0.5 * 0.03 * math.sqrt(trade / adv) * 10000.0
        expected_round = 2 * expected_side
        got = estimate_round_trip_cost_bps(dv, adv, trade, half_spread_bps=5.0, impact_coeff=0.5)
        self.assertAlmostEqual(got, expected_round, places=10)
        cap = capacity_for_cost(dv, adv, got, half_spread_bps=5.0, impact_coeff=0.5)
        self.assertAlmostEqual(cap, trade, places=4)
        self.assertEqual(
            capacity_for_cost(dv, adv, 5.0, half_spread_bps=5.0, impact_coeff=0.5),
            0.0,
        )
        self.assertTrue(math.isinf(capacity_for_cost(dv, adv, 50.0, half_spread_bps=5.0, impact_coeff=0.0)))
        arr = estimate_round_trip_cost_bps(
            np.array([0.02, 0.03]), np.array([1e8, 1e8]), 1e7,
            half_spread_bps=5.0, impact_coeff=0.3,
        )
        self.assertEqual(arr.shape, (2,))
        with self.assertRaises(ValueError):
            estimate_round_trip_cost_bps(0.02, 0.0, 1e7)

    def test_capacity_report(self):
        dv = np.linspace(0.02, 0.05, 20)
        adv = np.full(20, 2e8)
        report = capacity_report(
            dv, adv, target_round_trip_bps=100.0,
            reference_trade_value=1e7, half_spread_bps=5.0, impact_coeff=0.3,
        )
        self.assertEqual(report["n_assets"], 20)
        costs = report["cost_at_reference_trade_bps"]
        self.assertLessEqual(costs["p25"], costs["p50"])
        self.assertLessEqual(costs["p50"], costs["p75"])
        cap = report["capacity_by_target_cost"]
        self.assertLessEqual(cap["p25"], cap["p50"])
        self.assertLessEqual(cap["p50"], cap["p75"])
        self.assertGreater(cap["p25"], 0)
        with self.assertRaises(ValueError):
            capacity_report([0.02], [1e8, 2e8])


if __name__ == "__main__":
    unittest.main()
