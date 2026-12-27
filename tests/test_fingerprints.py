import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from aqbt_eval.fingerprints import (
    compare_fingerprints,
    fingerprint_frame,
    fingerprint_series,
    load_fingerprint,
    save_fingerprint,
)


class FingerprintTests(unittest.TestCase):
    def test_series_fingerprint(self):
        values = [100.0, 101.25, 99.5, 103.0]
        a = fingerprint_series(values)
        b = fingerprint_series(values)
        c = fingerprint_series([100.0, 101.25, 99.5, 104.0])
        self.assertEqual(a["hash"], b["hash"])
        self.assertNotEqual(a["hash"], c["hash"])
        self.assertEqual(a["n"], 4)
        self.assertAlmostEqual(a["first"], 100.0)
        self.assertAlmostEqual(a["last"], 103.0)
        self.assertAlmostEqual(a["mean"], np.mean(values))
        self.assertAlmostEqual(a["std"], np.std(values))
        self.assertEqual(fingerprint_series([1.0, float("nan"), 2.0])["n"], 2)
        self.assertEqual(fingerprint_series([1.000000001, 2.0], n_round=6)["n"], 2)
        self.assertEqual(
            fingerprint_series([1.000000001, 2.0], n_round=6)["hash"],
            fingerprint_series([1.000000002, 2.0], n_round=6)["hash"],
        )
        with self.assertRaises(ValueError):
            fingerprint_series([])
        with self.assertRaises(ValueError):
            fingerprint_series([float("nan"), float("inf")])

    def test_frame_fingerprint(self):
        df = pd.DataFrame({
            "date": pd.bdate_range("2025-01-01", periods=4),
            "capital": [100.0, 101.0, 99.0, 102.0],
            "x": [1.0, 2.0, 3.0, 4.0],
            "name": ["a", "b", "c", "d"],
        })
        a = fingerprint_frame(df, key_cols=["date"])
        reordered_cols = fingerprint_frame(df[["x", "name", "capital", "date"]], key_cols=["date"])
        shuffled_rows = fingerprint_frame(df.sample(frac=1.0, random_state=1), key_cols=["date"])
        self.assertEqual(a["hash"], reordered_cols["hash"])
        self.assertEqual(a["hash"], shuffled_rows["hash"])
        self.assertEqual(a["n"], 4)
        self.assertEqual(a["numeric_cols"], ["capital", "x"])
        self.assertEqual(len(a["first"]), 19)  # 2025-01-01 00:00:00
        changed = df.copy()
        changed.loc[1, "capital"] = 105.0
        self.assertNotEqual(a["hash"], fingerprint_frame(changed, key_cols=["date"])["hash"])
        with self.assertRaises(ValueError):
            fingerprint_frame(pd.DataFrame({"name": ["a", "b"]}))
        with self.assertRaises(TypeError):
            fingerprint_frame([1, 2, 3])

    def test_compare_exact_and_tolerant(self):
        values = np.linspace(100.0, 120.0, 50)
        baseline = fingerprint_series(values)
        current = fingerprint_series(values)
        diff = fingerprint_series(values * 1.01)
        self.assertTrue(compare_fingerprints(current, baseline)["passed"])
        self.assertFalse(compare_fingerprints(diff, baseline)["passed"])
        tolerant = compare_fingerprints(diff, baseline, rtol=0.02)
        self.assertTrue(tolerant["passed"], tolerant["differences"])
        tight = compare_fingerprints(diff, baseline, rtol=0.001)
        self.assertFalse(tight["passed"])
        self.assertTrue(tight["differences"])
        df = pd.DataFrame({
            "date": pd.bdate_range("2025-01-01", periods=4),
            "capital": [100.0, 101.0, 99.0, 102.0],
        })
        fb = fingerprint_frame(df, key_cols=["date"])
        fp = fingerprint_frame(df.assign(capital=df["capital"] * 1.01), key_cols=["date"])
        self.assertFalse(compare_fingerprints(fp, fb)["passed"])
        self.assertTrue(compare_fingerprints(fp, fb, rtol=0.02)["passed"])

    def test_save_load(self):
        fp = fingerprint_series([1.0, 2.0, 3.0])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "fp.json"
            returned = save_fingerprint(fp, path)
            self.assertEqual(returned, str(path))
            self.assertEqual(load_fingerprint(path), fp)
            with self.assertRaises(ValueError):
                path.write_text("[]", encoding="utf-8")
                load_fingerprint(path)


if __name__ == "__main__":
    unittest.main()
