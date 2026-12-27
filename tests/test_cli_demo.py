import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from aqbt_eval.demo import generate_demo_equities, run_demo


class DemoTests(unittest.TestCase):
    def test_demo_outputs_and_story(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_demo(Path(tmp) / "demo")
            out = Path(result["out_dir"])
            for name in (
                "demo_report.html",
                "demo_report.json",
                "equity_base.csv",
                "equity_candidate.csv",
            ):
                self.assertTrue((out / name).exists(), name)
            payload = json.loads((out / "demo_report.json").read_text(encoding="utf-8"))
            self.assertTrue(payload["synthetic_only"])
            self.assertEqual(payload["demo_seed"], 20261226)
            paired = payload["resolution"]["paired_daily"]
            window = payload["resolution"]["window_sharpe"]
            self.assertTrue(paired["significant_5pct"])
            self.assertLess(paired["newey_west_p"], 0.05)
            self.assertGreater(paired["newey_west_t"], 2.0)
            self.assertFalse(window["distinguishable"])
            self.assertGreater(window["threshold"], abs(window["delta_mean"]))
            self.assertEqual(len(window["per_window"]), 8)
            self.assertIsNotNone(payload["costs"]["breakeven_cost"])
            self.assertGreater(payload["costs"]["breakeven_cost"], 0.0)
            self.assertEqual(len(payload["costs"]["cost_table"]), 4)
            self.assertEqual(payload["splits"]["total"], 12)
            self.assertTrue(payload["fingerprints"]["exact_check"]["passed"])
            self.assertFalse(payload["fingerprints"]["perturbed_check"]["passed"])
            self.assertIn("annual_return", payload["metrics"]["candidate"])
            self.assertIn("alpha_annual", payload["metrics"]["candidate"])
            self.assertGreater(payload["capacity"]["n_assets"], 0)
            html = (out / "demo_report.html").read_text(encoding="utf-8")
            self.assertIn("配对日频检验", html)
            self.assertIn("成本", html)
            self.assertIn("黄金指纹", html)


class CliTests(unittest.TestCase):
    def _run(self, cwd: Path, env: dict, *args: str):
        return subprocess.run(
            [sys.executable, "-m", "aqbt_eval", *args],
            cwd=str(cwd), env=env, capture_output=True, text=True, timeout=120,
        )

    def test_cli_demo_paired_metrics_fingerprint(self):
        root = Path(__file__).resolve().parents[1]
        env = os.environ.copy()
        env["PYTHONPATH"] = str(root / "src") + os.pathsep + env.get("PYTHONPATH", "")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            proc = self._run(root, env, "demo", "--out-dir", str(tmp_path / "demo"))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("paired daily", proc.stdout)
            self.assertTrue((tmp_path / "demo" / "demo_report.html").exists())

            base, candidate = generate_demo_equities()
            base_csv = tmp_path / "base.csv"
            new_csv = tmp_path / "new.csv"
            base.to_csv(base_csv, index=False)
            candidate.to_csv(new_csv, index=False)
            paired_json = tmp_path / "paired.json"
            proc = self._run(
                root, env, "paired-test",
                "--base", str(base_csv), "--new", str(new_csv),
                "--lag", "5", "--json", str(paired_json),
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("newey_west_t", proc.stdout)
            report = json.loads(paired_json.read_text(encoding="utf-8"))
            self.assertTrue(report["significant_5pct"])

            metrics_json = tmp_path / "metrics.json"
            proc = self._run(
                root, env, "metrics",
                "--equity", str(new_csv), "--benchmark", str(base_csv),
                "--json", str(metrics_json),
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            metrics = json.loads(metrics_json.read_text(encoding="utf-8"))
            self.assertIn("sharpe", metrics)
            self.assertIn("beta", metrics)

            fp_json = tmp_path / "fp.json"
            proc = self._run(
                root, env, "fingerprint",
                "--input", str(new_csv), "--column", "capital", "--out", str(fp_json),
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            fp = json.loads(fp_json.read_text(encoding="utf-8"))
            self.assertEqual(fp["n"], len(candidate))
            self.assertIn("hash", fp)

            proc = self._run(
                root, env, "fingerprint",
                "--input", str(new_csv), "--column", "missing_column",
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("column not found", proc.stderr)


if __name__ == "__main__":
    unittest.main()
