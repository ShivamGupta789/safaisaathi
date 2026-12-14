"""Tests for Step 5 overflow prediction: examples, split, leakage, evaluation metrics.

These do not call XGBoost (see test_overflow_model.py for that) and need only numpy.
Unittest style: runs under pytest too.
"""
import dataclasses
import math
import unittest
from datetime import timedelta

import numpy as np

from safaisaathi_ai.prediction.overflow.dataset import (
    SyntheticConfig, generate_synthetic_readings,
)
from safaisaathi_ai.prediction.overflow.features import (
    FEATURE_NAMES, FeatureConfig, build_feature_row,
)
from safaisaathi_ai.prediction.overflow.training import (
    TrainingConfig, build_examples, mae, r2, regression_metrics, rmse, split_bins,
)

CFG = SyntheticConfig(n_bins=10, n_days=8)


class MetricTests(unittest.TestCase):
    def test_mae(self):
        self.assertAlmostEqual(mae([1, 2, 3], [2, 2, 5]), (1 + 0 + 2) / 3)

    def test_rmse(self):
        self.assertAlmostEqual(rmse([1, 2, 3], [2, 2, 5]), math.sqrt((1 + 0 + 4) / 3))

    def test_r2_known_values(self):
        y = [1.0, 2.0, 3.0, 4.0]
        self.assertAlmostEqual(r2(y, y), 1.0)
        self.assertAlmostEqual(r2(y, [2.5] * 4), 0.0)                       # predicting the mean
        self.assertAlmostEqual(r2(y, [1.5, 2.5, 3.5, 4.5]), 1 - 1.0 / 5.0)  # ss_res=1, ss_tot=5

    def test_r2_can_be_negative(self):
        self.assertLess(r2([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]), 0.0)

    def test_r2_is_nan_for_constant_target(self):
        self.assertTrue(math.isnan(r2([5.0, 5.0, 5.0], [4.0, 5.0, 6.0])))

    def test_perfect_prediction(self):
        m = regression_metrics([1.0, 2.0, 9.0], [1.0, 2.0, 9.0])
        self.assertEqual(m, {"mae_hours": 0.0, "rmse_hours": 0.0, "r2": 1.0})

    def test_metric_keys_are_the_requested_ones_only(self):
        self.assertEqual(set(regression_metrics([1.0, 2.0], [1.5, 2.5])),
                         {"mae_hours", "rmse_hours", "r2"})

    def test_rmse_is_never_below_mae(self):
        rng = np.random.default_rng(0)
        a, b = rng.normal(size=50), rng.normal(size=50)
        self.assertGreaterEqual(rmse(a, b), mae(a, b))

    def test_agrees_with_numpy_reference(self):
        rng = np.random.default_rng(1)
        a, b = rng.uniform(0, 72, 200), rng.uniform(0, 72, 200)
        self.assertAlmostEqual(mae(a, b), float(np.abs(a - b).mean()))
        self.assertAlmostEqual(r2(a, b), 1 - ((a - b) ** 2).sum() / ((a - a.mean()) ** 2).sum())

    def test_invalid_inputs(self):
        for yt, yp in (([], []), ([1, 2], [1]), ([[1, 2]], [[1, 2]]), ([1, float("nan")], [1, 2]),
                       ([1, 2], [1, float("inf")])):
            with self.subTest(yt=yt, yp=yp):
                with self.assertRaises(ValueError):
                    mae(yt, yp)


class SplitTests(unittest.TestCase):
    IDS = [f"b{i:02d}" for i in range(20)]

    def test_deterministic(self):
        self.assertEqual(split_bins(self.IDS, 42), split_bins(self.IDS, 42))
        self.assertEqual(split_bins(self.IDS, 42), split_bins(list(reversed(self.IDS)), 42))

    def test_seed_changes_the_split(self):
        self.assertNotEqual(split_bins(self.IDS, 1), split_bins(self.IDS, 2))

    def test_splits_are_disjoint_and_cover_all_bins(self):
        s = split_bins(self.IDS, 42)
        all_ids = s["train"] + s["validation"] + s["test"]
        self.assertEqual(sorted(all_ids), sorted(self.IDS))
        self.assertEqual(len(set(all_ids)), len(all_ids))

    def test_proportions(self):
        s = split_bins(self.IDS, 42)
        self.assertEqual((len(s["train"]), len(s["validation"]), len(s["test"])), (14, 3, 3))

    def test_repeated_ids_count_once(self):
        s = split_bins(self.IDS * 5, 42)
        self.assertEqual(sum(len(v) for v in s.values()), len(self.IDS))

    def test_tiny_inputs_still_fill_every_split(self):
        s = split_bins(["a", "b", "c"], 42)
        self.assertTrue(all(len(v) == 1 for v in s.values()))

    def test_too_few_bins(self):
        with self.assertRaises(ValueError):
            split_bins(["a", "b"], 42)

    def test_invalid_training_fractions(self):
        for tf, vf in ((0.0, 0.1), (0.9, 0.2), (0.5, 1.0), (1.0, 0.1)):
            with self.subTest(tf=tf, vf=vf):
                with self.assertRaises(ValueError):
                    TrainingConfig(train_frac=tf, val_frac=vf)


class ExampleBuildingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = generate_synthetic_readings(CFG)
        cls.ex = build_examples(cls.records)

    def test_shapes_and_names(self):
        n = len(self.ex.y)
        self.assertEqual(self.ex.X.shape, (n, len(FEATURE_NAMES)))
        self.assertEqual(len(self.ex.bin_ids), n)
        self.assertEqual(len(self.ex.timestamps), n)
        self.assertEqual(self.ex.feature_names, FEATURE_NAMES)

    def test_rows_without_history_are_skipped_not_invented(self):
        self.assertEqual(len(self.ex.y) + self.ex.n_skipped_insufficient_history, len(self.records))
        self.assertGreater(self.ex.n_skipped_insufficient_history, 0)      # first row of every bin
        self.assertLess(self.ex.n_skipped_insufficient_history, len(self.records) * 0.1)

    def test_features_are_finite_except_for_documented_missing_values(self):
        names = list(FEATURE_NAMES)
        nan_cols = {names[j] for j in np.where(np.isnan(self.ex.X).any(axis=0))[0]}
        self.assertTrue(nan_cols <= {"temperature_c", "fill_rate_3h", "fill_rate_6h"}, nan_cols)
        self.assertFalse(np.isinf(self.ex.X).any())

    def test_target_matches_the_record_label(self):
        by_key = {(r.bin_id, r.timestamp): r.hours_to_overflow for r in self.records}
        for bid, ts, y in zip(self.ex.bin_ids, self.ex.timestamps, self.ex.y):
            self.assertEqual(by_key[(bid, ts)], y)

    def test_deterministic(self):
        again = build_examples(self.records)
        np.testing.assert_array_equal(self.ex.X, again.X)
        np.testing.assert_array_equal(self.ex.y, again.y)


class LeakageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = generate_synthetic_readings(CFG)
        cls.full = build_examples(cls.records)

    def test_truncating_the_future_does_not_change_earlier_rows(self):
        """Features of every row must be identical if all later readings are removed."""
        cutoff = CFG.start + timedelta(hours=100)
        truncated = build_examples([r for r in self.records if r.timestamp <= cutoff])
        n = len(truncated.y)
        self.assertGreater(n, 100)
        keep = [i for i, ts in enumerate(self.full.timestamps) if ts <= cutoff]
        self.assertEqual(len(keep), n)
        np.testing.assert_array_equal(self.full.X[keep], truncated.X)

    def test_changing_future_labels_and_fills_does_not_change_earlier_features(self):
        cutoff = CFG.start + timedelta(hours=120)
        tampered = [
            dataclasses.replace(r, fill_pct=100.0 - r.fill_pct, hours_to_overflow=0.0)
            if r.timestamp > cutoff else r
            for r in self.records
        ]
        other = build_examples(tampered)
        # tampering changes which later rows are skipped, so align rows by (bin, timestamp)
        other_row = {(b, t): i for i, (b, t) in enumerate(zip(other.bin_ids, other.timestamps))}
        compared = 0
        for i, (b, t) in enumerate(zip(self.full.bin_ids, self.full.timestamps)):
            if t <= cutoff:
                np.testing.assert_array_equal(self.full.X[i], other.X[other_row[(b, t)]])
                compared += 1
        self.assertGreater(compared, 500)

    def test_each_row_equals_a_single_call_with_only_earlier_history(self):
        by_bin = {}
        for r in self.records:
            by_bin.setdefault(r.bin_id, []).append(r)
        bid = "synthetic_bin_003"
        series = by_bin[bid]
        idx = {(b, t): i for i, (b, t) in enumerate(zip(self.full.bin_ids, self.full.timestamps))}
        for k in (30, 100, 150):
            r = series[k]
            earlier = [(s.timestamp, s.fill_pct) for s in series[:k]]
            row = build_feature_row(r.timestamp, r.fill_pct, earlier, r.waste_type, r.temperature_c)
            np.testing.assert_array_equal(row.values, self.full.X[idx[(bid, r.timestamp)]])

    def test_label_columns_are_not_features(self):
        self.assertNotIn("hours_to_overflow", FEATURE_NAMES)

    def test_every_row_has_only_earlier_timestamps_in_its_history(self):
        row = build_feature_row(
            self.records[50].timestamp, self.records[50].fill_pct,
            [(r.timestamp, r.fill_pct) for r in self.records[:80]    # includes future readings
             if r.bin_id == self.records[50].bin_id],
            self.records[50].waste_type, self.records[50].temperature_c)
        self.assertGreater(row.n_ignored_not_prior, 0)               # future readings were seen...
        clean = build_feature_row(
            self.records[50].timestamp, self.records[50].fill_pct,
            [(r.timestamp, r.fill_pct) for r in self.records[:50]],
            self.records[50].waste_type, self.records[50].temperature_c)
        np.testing.assert_array_equal(row.values, clean.values)      # ...and had no effect

    def test_train_validation_test_bins_are_disjoint(self):
        s = split_bins(self.full.bin_ids, 42)
        train, val, test = set(s["train"]), set(s["validation"]), set(s["test"])
        self.assertFalse(train & val or train & test or val & test)
        ids = np.asarray(self.full.bin_ids)
        for name, members in s.items():
            self.assertTrue(np.isin(ids, members).any(), name)

    def test_no_row_belongs_to_two_splits(self):
        s = split_bins(self.full.bin_ids, 42)
        ids = np.asarray(self.full.bin_ids)
        masks = [np.isin(ids, s[k]) for k in ("train", "validation", "test")]
        self.assertTrue(np.all(sum(m.astype(int) for m in masks) == 1))


if __name__ == "__main__":
    unittest.main()
