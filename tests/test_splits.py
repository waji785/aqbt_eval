import unittest

import pandas as pd

from aqbt_eval.splits import splits_frame, walk_forward_splits


class SplitTests(unittest.TestCase):
    def test_rolling_and_expanding(self):
        dates = pd.bdate_range("2020-01-01", periods=100)
        rolling = walk_forward_splits(dates, train_size=40, test_size=20, step=20, mode="rolling")
        self.assertEqual(len(rolling), 3)
        self.assertEqual(rolling[0].train_start, dates[0])
        self.assertEqual(rolling[0].train_end, dates[39])
        self.assertEqual(rolling[0].test_start, dates[40])
        self.assertEqual(rolling[0].test_end, dates[59])
        self.assertEqual(rolling[1].train_start, dates[20])
        self.assertEqual(rolling[2].test_end, dates[99])
        for s in rolling:
            self.assertLess(s.train_end, s.test_start)
            self.assertEqual(s.n_train, 40)
            self.assertEqual(s.n_test, 20)

        expanding = walk_forward_splits(dates, train_size=40, test_size=20, step=20, mode="expanding")
        self.assertEqual(len(expanding), 3)
        self.assertEqual(expanding[0].train_start, dates[0])
        self.assertEqual(expanding[1].train_start, dates[0])
        self.assertEqual(expanding[1].n_train, 60)
        self.assertEqual(expanding[2].n_train, 80)
        for s in expanding:
            self.assertLess(s.train_end, s.test_start)

    def test_step_overlap_and_partial_test(self):
        dates = pd.bdate_range("2020-01-01", periods=100)
        overlap = walk_forward_splits(dates, train_size=20, test_size=20, step=10)
        self.assertEqual(len(overlap), 7)
        for s in overlap:
            self.assertLess(s.train_end, s.test_start)
        short = pd.bdate_range("2020-01-01", periods=105)
        full = walk_forward_splits(short, train_size=40, test_size=20, step=20)
        partial = walk_forward_splits(short, train_size=40, test_size=20, step=20, require_full_test=False)
        self.assertEqual(len(full), 3)
        self.assertEqual(len(partial), 4)
        self.assertEqual(partial[-1].n_test, 5)
        self.assertEqual(partial[-1].test_end, short[-1])

    def test_dates_cleanup_and_frame(self):
        dates = list(pd.bdate_range("2020-01-01", periods=30))[::-1]
        dates = dates + dates[:3]
        splits = walk_forward_splits(dates, train_size=10, test_size=5, step=5)
        self.assertGreaterEqual(len(splits), 3)
        frame = splits_frame(splits)
        self.assertEqual(frame.loc[0, "split"], 0)
        self.assertIn("train_start", frame.columns)
        self.assertEqual(len(str(splits[0].to_dict()["train_start"])), 10)

    def test_invalid_and_empty(self):
        dates = pd.bdate_range("2020-01-01", periods=5)
        self.assertEqual(walk_forward_splits(dates, train_size=10, test_size=2), [])
        with self.assertRaises(ValueError):
            walk_forward_splits(dates, train_size=0, test_size=2)
        with self.assertRaises(ValueError):
            walk_forward_splits(dates, train_size=2, test_size=0)
        with self.assertRaises(ValueError):
            walk_forward_splits(dates, train_size=2, test_size=2, step=0)
        with self.assertRaises(ValueError):
            walk_forward_splits(dates, train_size=2, test_size=2, mode="invalid")
        with self.assertRaises(ValueError):
            walk_forward_splits(["bad-date"], 1, 1)


if __name__ == "__main__":
    unittest.main()
