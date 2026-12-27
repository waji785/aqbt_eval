import math
import unittest

import numpy as np
import pandas as pd

from aqbt_eval.demo import generate_demo_equities
from aqbt_eval.evaluation import (
    daily_returns,
    multiple_testing_correction,
    newey_west_se,
    newey_west_t,
    paired_daily_test,
    resolution_report,
    t_critical,
    window_sharpe_diagnostic,
    window_sharpe_table,
    window_sharpe_test,
)


def _equity_from_returns(returns, dates, window=1):
    returns = np.asarray(returns, dtype=float)
    return pd.DataFrame({
        "window": window,
        "date": dates,
        "capital": 1_000_000.0 * np.cumprod(1.0 + returns),
    })


class EvaluationTests(unittest.TestCase):
    def test_newey_west_t_manual_formula(self):
        d = np.array([
            0.01, 0.02, -0.005, 0.015, 0.0, 0.012, -0.003, 0.008,
            0.011, -0.004, 0.006, 0.009, 0.002, -0.006, 0.007, 0.004,
            0.001, 0.005, -0.002, 0.003,
        ])
        lag = 3
        n = len(d)
        mu = d.mean()
        e = d - mu
        s = (e @ e) / n
        for k in range(1, lag + 1):
            s += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
        expected_se = math.sqrt(s / n)
        expected_t = mu / expected_se
        self.assertAlmostEqual(newey_west_se(d, lag=lag), expected_se, places=12)
        self.assertAlmostEqual(newey_west_t(d, lag=lag), expected_t, places=10)
        self.assertTrue(np.isnan(newey_west_t(d[:5])))

    def test_paired_daily_test_detects_edge(self):
        rng = np.random.default_rng(123)
        dates = pd.bdate_range("2024-01-02", periods=80)
        rows_b, rows_n = [], []
        for w in range(1, 5):
            rb = rng.normal(0.0, 0.01, len(dates))
            diff = 0.0008 + rng.normal(0.0, 0.0015, len(dates))
            rows_b.append(_equity_from_returns(rb, dates, window=w))
            rows_n.append(_equity_from_returns(rb + diff, dates, window=w))
        base = pd.concat(rows_b, ignore_index=True)
        new = pd.concat(rows_n, ignore_index=True)
        report = paired_daily_test(base, new, lag=5)
        self.assertEqual(report["n_windows"], 4)
        self.assertEqual(report["n_days"], 4 * (len(dates) - 1))
        self.assertAlmostEqual(report["mean_diff"], 0.0008, delta=0.0003)
        self.assertGreater(report["newey_west_t"], 3.0)
        self.assertLess(report["newey_west_p"], 0.05)
        self.assertTrue(report["significant_5pct"])
        self.assertGreater(report["ir_diff"], 0.0)
        self.assertGreater(report["pct_days_positive"], 0.5)

    def test_paired_daily_test_duplicates_and_errors(self):
        dates = pd.bdate_range("2024-01-02", periods=15)
        base = _equity_from_returns(np.full(15, 0.001), dates)
        new = _equity_from_returns(np.full(15, 0.002), dates)
        # duplicate (window, date) keeps the last row
        base_dup = pd.concat([base, base.iloc[[-1]].assign(capital=base["capital"].iloc[-1] * 1.1)], ignore_index=True)
        report = paired_daily_test(base_dup, new)
        self.assertEqual(report["duplicates_dropped_base"], 1)
        self.assertEqual(report["duplicates_dropped_new"], 0)
        with self.assertRaises(ValueError):
            paired_daily_test(base[["window", "date"]], new)
        with self.assertRaises(ValueError):
            paired_daily_test(base, new.iloc[:2])
        with self.assertRaises(ValueError):
            paired_daily_test(base.iloc[:1], new.iloc[:1])
        with self.assertRaises(TypeError):
            paired_daily_test([1, 2, 3], new)

    def test_series_input_and_window_boundaries(self):
        dates = pd.bdate_range("2024-01-02", periods=30)
        s = pd.DataFrame({"date": dates, "capital": 100 * np.cumprod(np.full(30, 1.001))})
        r = daily_returns(s)
        self.assertEqual(len(r), 29)
        self.assertEqual(float(r["window"].iloc[0]), 0.0)
        # returns do not cross window boundaries
        multi = pd.concat([
            _equity_from_returns(np.full(10, 0.01), dates[:10], window=1),
            _equity_from_returns(np.full(10, 0.02), dates[10:20], window=2),
        ], ignore_index=True)
        rm = daily_returns(multi)
        self.assertEqual(len(rm), 9 + 9)
        self.assertEqual(int((rm["window"] == 1).sum()), 9)
        self.assertEqual(int((rm["window"] == 2).sum()), 9)

    def test_window_sharpe_and_power(self):
        table = window_sharpe_table(_equity_from_returns(np.full(30, 0.001), pd.bdate_range("2024-01-02", periods=30)), risk_free=0.0)
        self.assertEqual(len(table), 1)
        self.assertEqual(int(table["window"].iloc[0]), 1)
        self.assertEqual(table["n_returns"].iloc[0], 29)
        # constant return has zero std -> Sharpe is NaN
        self.assertTrue(np.isnan(table["sharpe"].iloc[0]))
        self.assertEqual(t_critical(0.05, 7), 2.365)
        low_power = window_sharpe_test([0.10, -0.20, 0.05, 0.00, 0.15, -0.05, 0.08, -0.10])
        self.assertEqual(low_power["n_windows"], 8)
        self.assertEqual(low_power["df"], 7)
        self.assertGreater(low_power["threshold"], abs(low_power["mean"]))
        self.assertFalse(low_power["distinguishable"])
        strong = window_sharpe_test([0.80, 0.82, 0.78, 0.81, 0.79, 0.83, 0.80, 0.77])
        self.assertTrue(strong["distinguishable"])
        self.assertGreater(strong["t"], 2.0)
        short = window_sharpe_test([0.1])
        self.assertEqual(short["n_windows"], 1)
        self.assertFalse(short["distinguishable"])

    def test_window_sharpe_diagnostic(self):
        dates = pd.bdate_range("2024-01-02", periods=60)
        rng = np.random.default_rng(5)
        rows_b, rows_n = [], []
        for w in range(1, 7):
            rb = rng.normal(0.0, 0.01, 60)
            rows_b.append(_equity_from_returns(rb, dates, window=w))
            rows_n.append(_equity_from_returns(rb + 0.0005, dates, window=w))
        diag = window_sharpe_diagnostic(
            pd.concat(rows_b, ignore_index=True),
            pd.concat(rows_n, ignore_index=True),
        )
        self.assertEqual(len(diag["per_window"]), 6)
        for key in ("base_mean_sharpe", "new_mean_sharpe", "delta_mean", "threshold", "distinguishable"):
            self.assertIn(key, diag)

    def test_demo_resolution_story(self):
        base, candidate = generate_demo_equities()
        report = resolution_report(base, candidate, lag=5)
        self.assertEqual(report["summary"]["n_windows"], 8)
        self.assertTrue(report["summary"]["paired_significant_5pct"])
        self.assertFalse(report["summary"]["window_distinguishable"])
        self.assertLess(report["paired_daily"]["newey_west_p"], 0.05)
        self.assertGreater(report["window_sharpe"]["threshold"], abs(report["window_sharpe"]["delta_mean"]))

    def test_multiple_testing_correction(self):
        bonf = multiple_testing_correction([0.01, 0.04, 0.03], method="bonferroni", alpha=0.05)
        self.assertEqual(bonf["adjusted_p_values"], [0.03, 0.12, 0.09])
        self.assertEqual(bonf["rejected"], [True, False, False])
        bh = multiple_testing_correction([0.01, 0.04, 0.2], method="bh", alpha=0.05)
        self.assertEqual(bh["n_tested"], 3)
        self.assertAlmostEqual(bh["adjusted_p_values"][0], 0.03, places=12)
        self.assertAlmostEqual(bh["adjusted_p_values"][1], 0.06, places=12)
        self.assertAlmostEqual(bh["adjusted_p_values"][2], 0.2, places=12)
        self.assertEqual(bh["rejected"], [True, False, False])
        with_nan = multiple_testing_correction([0.01, float("nan"), 0.02])
        self.assertTrue(np.isnan(with_nan["adjusted_p_values"][1]))
        self.assertEqual(with_nan["n_tested"], 2)
        with self.assertRaises(ValueError):
            multiple_testing_correction([0.1], method="unknown")
        with self.assertRaises(ValueError):
            t_critical(alpha=0.0)


if __name__ == "__main__":
    unittest.main()
