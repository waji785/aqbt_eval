import math
import unittest

import numpy as np
import pandas as pd

from aqbt_eval.metrics import monthly_returns_table, performance_metrics


class MetricsTests(unittest.TestCase):
    def test_known_equity_metrics(self):
        dates = pd.bdate_range("2025-01-02", periods=5)
        equity = pd.Series([100.0, 120.0, 90.0, 110.0, 100.0], index=dates)
        m = performance_metrics(equity, risk_free_rate=0.0)
        rets = np.diff(equity.to_numpy()) / equity.to_numpy()[:-1]
        self.assertEqual(m["n_days"], 5)
        self.assertEqual(m["n_returns"], 4)
        self.assertAlmostEqual(m["total_return"], 0.0, places=12)
        self.assertAlmostEqual(m["annual_return"], 0.0, places=12)
        self.assertAlmostEqual(m["max_drawdown"], -0.25, places=12)
        self.assertAlmostEqual(m["win_rate"], 0.5, places=12)
        expected_pf = rets[rets > 0].sum() / abs(rets[rets < 0].sum())
        self.assertAlmostEqual(m["profit_factor"], expected_pf, places=12)
        expected_vol = np.std(rets, ddof=1) * math.sqrt(252)
        self.assertAlmostEqual(m["annual_vol"], expected_vol, places=12)
        expected_sharpe = np.mean(rets) / np.std(rets, ddof=1) * math.sqrt(252)
        self.assertAlmostEqual(m["sharpe"], expected_sharpe, places=12)
        self.assertAlmostEqual(m["var_95"], np.percentile(rets, 5), places=12)
        downside = np.minimum(rets, 0.0)
        expected_sortino = np.mean(rets) / math.sqrt(np.mean(downside ** 2)) * math.sqrt(252)
        self.assertAlmostEqual(m["sortino"], expected_sortino, places=12)
        self.assertAlmostEqual(m["best_day"], max(rets), places=12)
        self.assertAlmostEqual(m["worst_day"], min(rets), places=12)

    def test_calmar_and_dataframe_input(self):
        dates = pd.bdate_range("2025-01-02", periods=60)
        returns = np.full(60, 0.001)
        returns[20:25] = -0.002
        equity = 1_000_000 * np.cumprod(1 + returns)
        df = pd.DataFrame({"Date": dates, "Capital": equity})
        m = performance_metrics(df)
        self.assertGreater(m["annual_return"], 0)
        self.assertLess(m["max_drawdown"], 0)
        self.assertGreater(m["calmar"], 0)
        self.assertTrue(all(not isinstance(v, float) or math.isfinite(v) for v in m.values()))

    def test_benchmark_stats(self):
        dates = pd.bdate_range("2025-01-02", periods=60)
        rng = np.random.default_rng(42)
        rb = rng.normal(0.0005, 0.01, 60)
        benchmark = pd.Series(1e6 * np.cumprod(1 + rb), index=dates)
        strategy = pd.Series(1e6 * np.cumprod(1 + rb), index=dates)
        m = performance_metrics(strategy, benchmark=benchmark)
        self.assertAlmostEqual(m["beta"], 1.0, places=10)
        self.assertAlmostEqual(m["alpha_annual"], 0.0, places=10)
        self.assertAlmostEqual(m["tracking_error"], 0.0, places=10)
        self.assertIsNone(m["information_ratio"])
        self.assertAlmostEqual(m["correlation"], 1.0, places=10)
        self.assertEqual(m["benchmark_n_returns"], m["n_returns"])
        # different length without datetime alignment uses overlapping tail
        short = strategy.iloc[10:]
        m2 = performance_metrics(short, benchmark=benchmark)
        self.assertEqual(m2["benchmark_n_returns"], 49)

    def test_monthly_returns_table(self):
        # Last business day prices by month, so month-end returns are known.
        idx = pd.to_datetime(["2025-01-31", "2025-02-28", "2025-03-31"])
        s = pd.Series([100.0, 110.0, 99.0], index=idx)
        table = monthly_returns_table(s)
        self.assertEqual(table.index.tolist(), [2025])
        self.assertAlmostEqual(table.loc[2025, 2], 10.0, places=6)
        self.assertAlmostEqual(table.loc[2025, 3], -10.0, places=6)
        with self.assertRaises(ValueError):
            monthly_returns_table(pd.Series([1.0, 2.0, 3.0]))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            performance_metrics(pd.Series([1.0]))
        with self.assertRaises(ValueError):
            performance_metrics(pd.Series([1.0, 0.0, 2.0]))
        with self.assertRaises(ValueError):
            performance_metrics(pd.DataFrame({"x": [1, 2]}))
        with self.assertRaises(TypeError):
            performance_metrics([1.0, 2.0])


if __name__ == "__main__":
    unittest.main()
