"""Tests for Step 5 overflow prediction: feature engineering and leakage rules.

These tests need only numpy (no xgboost, no pydantic). Unittest style: runs under pytest too.
"""
import math
import unittest
from datetime import datetime, timedelta, timezone

import numpy as np

from safaisaathi_ai.prediction.overflow.features import (
    DEFAULT_FEATURE_CONFIG, FEATURE_NAMES, WASTE_TYPES, FeatureConfig, InsufficientHistoryError,
    InvalidReadingError, OverflowFeatureError, build_feature_row, feature_names,
)

T = datetime(2025, 3, 5, 12, 0, tzinfo=timezone.utc)   # a Wednesday
IST = timezone(timedelta(hours=5, minutes=30))


def ago(hours):
    return T - timedelta(hours=hours)


def col(row, name):
    return float(row.values[row.names.index(name)])


def build(fill=50.0, history=((0, 0),), waste="plastic", temp=None, ts=T, cfg=DEFAULT_FEATURE_CONFIG):
    """history items are (hours_ago, fill_pct)."""
    hist = [(ago(h), f) for h, f in history]
    return build_feature_row(ts, fill, hist, waste, temp, cfg)


class FeatureLayoutTests(unittest.TestCase):
    def test_names_unique_and_match_vector(self):
        row = build(history=[(1, 40)])
        self.assertEqual(len(set(FEATURE_NAMES)), len(FEATURE_NAMES))
        self.assertEqual(row.values.shape, (len(FEATURE_NAMES),))
        self.assertEqual(row.names, FEATURE_NAMES)
        self.assertEqual(row.values.dtype, np.float64)

    def test_target_is_never_a_feature(self):
        for n in FEATURE_NAMES:
            self.assertNotIn("overflow", n)
            self.assertNotIn("hours_to", n)

    def test_names_follow_window_config(self):
        names = feature_names(FeatureConfig(windows_hours=(2.0, 12.0)))
        self.assertIn("fill_rate_2h", names)
        self.assertIn("fill_rate_12h", names)
        self.assertNotIn("fill_rate_24h", names)

    def test_one_hot_waste_type(self):
        for w in WASTE_TYPES:
            row = build(history=[(1, 40)], waste=w)
            hot = [n for n in row.names if n.startswith("waste_") and col(row, n) == 1.0]
            self.assertEqual(hot, [f"waste_{w}"])
            total = sum(col(row, f"waste_{x}") for x in WASTE_TYPES)
            self.assertEqual(total, 1.0)

    def test_waste_type_is_normalised(self):
        row = build(history=[(1, 40)], waste="  Plastic ")
        self.assertEqual(col(row, "waste_plastic"), 1.0)


class FillRateTests(unittest.TestCase):
    def test_fill_rate_last(self):
        row = build(fill=50, history=[(1, 40)])
        self.assertAlmostEqual(col(row, "fill_rate_last"), 10.0)

    def test_fill_rate_uses_elapsed_hours(self):
        row = build(fill=50, history=[(2, 40)])
        self.assertAlmostEqual(col(row, "fill_rate_last"), 5.0)

    def test_window_rates_use_oldest_reading_inside_each_window(self):
        row = build(fill=60, history=[(10, 10), (5, 20), (2, 40)])
        self.assertAlmostEqual(col(row, "fill_rate_last"), 10.0)       # (60-40)/2
        self.assertAlmostEqual(col(row, "fill_rate_3h"), 10.0)         # oldest within 3h: 2h ago
        self.assertAlmostEqual(col(row, "fill_rate_6h"), 8.0)          # 5h ago: (60-20)/5
        self.assertAlmostEqual(col(row, "fill_rate_24h"), 5.0)         # 10h ago: (60-10)/10

    def test_window_with_no_reading_is_nan_not_invented(self):
        row = build(fill=60, history=[(5, 20)])
        self.assertTrue(math.isnan(col(row, "fill_rate_3h")))
        self.assertAlmostEqual(col(row, "fill_rate_6h"), 8.0)

    def test_window_boundary_is_inclusive(self):
        row = build(fill=60, history=[(3, 30)])
        self.assertAlmostEqual(col(row, "fill_rate_3h"), 10.0)

    def test_history_order_does_not_matter(self):
        a = build(fill=60, history=[(10, 10), (5, 20), (2, 40)])
        b = build(fill=60, history=[(2, 40), (10, 10), (5, 20)])
        np.testing.assert_array_equal(a.values, b.values)

    def test_small_decrease_is_a_negative_rate_not_a_collection(self):
        row = build(fill=48, history=[(1, 50)])
        self.assertAlmostEqual(col(row, "fill_rate_last"), -2.0)
        self.assertFalse(row.collection_detected)


class BoundaryAndInvalidValueTests(unittest.TestCase):
    def test_boundary_fill_values_are_accepted(self):
        self.assertEqual(col(build(fill=0.0, history=[(1, 0)]), "fill_pct"), 0.0)
        self.assertEqual(col(build(fill=100.0, history=[(1, 99)]), "fill_pct"), 100.0)
        self.assertEqual(col(build(fill=100.0, history=[(1, 100)]), "fill_rate_last"), 0.0)
        self.assertEqual(col(build(fill=0.0, history=[(1, 0)]), "fill_rate_last"), 0.0)

    def test_invalid_current_fill(self):
        for bad in (-0.01, 100.01, float("nan"), float("inf"), -float("inf"), True, "50", None):
            with self.subTest(bad=bad):
                with self.assertRaises(InvalidReadingError):
                    build(fill=bad, history=[(1, 40)])

    def test_invalid_history_fill(self):
        for bad in (-1, 101, float("nan"), "x", None):
            with self.subTest(bad=bad):
                with self.assertRaises(InvalidReadingError) as ctx:
                    build(history=[(2, 30), (1, bad)])
                self.assertIn("history[1]", str(ctx.exception))

    def test_invalid_history_shape(self):
        with self.assertRaises(InvalidReadingError):
            build_feature_row(T, 50, [(ago(1), 40, "extra")], "plastic")
        with self.assertRaises(InvalidReadingError):
            build_feature_row(T, 50, [42], "plastic")

    def test_invalid_timestamps(self):
        for bad in (datetime(2025, 3, 5, 12, 0), "2025-03-05T12:00:00Z", None, 1_700_000_000):
            with self.subTest(bad=bad):
                with self.assertRaises(InvalidReadingError):
                    build_feature_row(bad, 50, [(ago(1), 40)], "plastic")
        with self.assertRaises(InvalidReadingError):
            build_feature_row(T, 50, [(datetime(2025, 3, 5, 11, 0), 40)], "plastic")

    def test_invalid_waste_types(self):
        for bad in ("glassy", "", None, 5, "e_waste"):
            with self.subTest(bad=bad):
                with self.assertRaises(InvalidReadingError):
                    build(history=[(1, 40)], waste=bad)

    def test_temperature(self):
        self.assertTrue(math.isnan(col(build(history=[(1, 40)], temp=None), "temperature_c")))
        self.assertTrue(math.isnan(col(build(history=[(1, 40)], temp=float("nan")), "temperature_c")))
        self.assertEqual(col(build(history=[(1, 40)], temp=31.5), "temperature_c"), 31.5)
        for bad in (200.0, -100.0, float("inf"), "hot", True):
            with self.subTest(bad=bad):
                with self.assertRaises(InvalidReadingError):
                    build(history=[(1, 40)], temp=bad)

    def test_all_input_errors_share_a_base_class(self):
        self.assertTrue(issubclass(InvalidReadingError, OverflowFeatureError))
        self.assertTrue(issubclass(InsufficientHistoryError, OverflowFeatureError))
        self.assertTrue(issubclass(OverflowFeatureError, ValueError))


class MissingAndInsufficientHistoryTests(unittest.TestCase):
    def test_no_history(self):
        for h in (None, [], ()):
            with self.subTest(h=h):
                with self.assertRaises(InsufficientHistoryError) as ctx:
                    build_feature_row(T, 50, h, "plastic")
                self.assertIn("no history", str(ctx.exception))

    def test_only_reading_too_close_in_time(self):
        with self.assertRaises(InsufficientHistoryError):
            build(history=[(0.1, 49)])           # 6 minutes < min_span_hours (0.25)

    def test_only_stale_reading(self):
        with self.assertRaises(InsufficientHistoryError) as ctx:
            build(history=[(30, 10)])            # older than the 24 h lookback
        self.assertIn("1 stale", str(ctx.exception))

    def test_stale_readings_are_ignored_but_counted(self):
        row = build(fill=50, history=[(30, 5), (1, 40)])
        self.assertEqual(row.n_ignored_stale, 1)
        self.assertEqual(row.n_history_used, 1)
        self.assertAlmostEqual(col(row, "fill_rate_last"), 10.0)

    def test_bin_emptied_right_before_now_leaves_no_cycle_history(self):
        with self.assertRaises(InsufficientHistoryError) as ctx:
            build(fill=2, history=[(3, 90), (1, 95)])
        self.assertIn("emptied", str(ctx.exception))

    def test_readings_not_before_now_do_not_count_as_history(self):
        with self.assertRaises(InsufficientHistoryError):
            build(history=[(-1, 60), (0, 55)])   # a future reading and one at the same instant


class CollectionResetTests(unittest.TestCase):
    def test_history_before_an_emptying_is_discarded(self):
        row = build(fill=8, history=[(3, 90), (2, 95), (1, 3)])
        self.assertTrue(row.collection_detected)
        self.assertEqual(row.n_history_used, 1)
        for name in ("fill_rate_last", "fill_rate_3h", "fill_rate_6h", "fill_rate_24h"):
            self.assertAlmostEqual(col(row, name), 5.0, msg=name)   # (8-3)/1h, not polluted by 90+

    def test_without_discarding_the_rate_would_be_wrong(self):
        with_reset = build(fill=8, history=[(3, 90), (2, 95), (1, 3)])
        plain = build(fill=8, history=[(1, 3)])
        np.testing.assert_array_equal(with_reset.values, plain.values)

    def test_drop_threshold_is_configurable(self):
        cfg = FeatureConfig(collection_drop_pct=60.0)
        row = build(fill=30, history=[(2, 80), (1, 40)], cfg=cfg)    # 40-pt fall < 60: not a reset
        self.assertFalse(row.collection_detected)
        row = build(fill=30, history=[(2, 80), (1, 40)])             # 40-pt fall >= 15: reset
        self.assertTrue(row.collection_detected)


class LeakageTests(unittest.TestCase):
    def test_future_readings_cannot_change_the_features(self):
        past = [(ago(3), 20.0), (ago(2), 30.0), (ago(1), 40.0)]
        base = build_feature_row(T, 50.0, past, "organic", 30.0)
        future = [(T + timedelta(hours=h), f) for h, f in ((1, 99.0), (2, 100.0), (5, 3.0))]
        polluted = build_feature_row(T, 50.0, past + future, "organic", 30.0)
        np.testing.assert_array_equal(base.values, polluted.values)
        self.assertEqual(polluted.n_ignored_not_prior, 3)
        self.assertEqual(base.n_ignored_not_prior, 0)

    def test_reading_at_the_same_instant_is_not_history(self):
        past = [(ago(1), 40.0)]
        base = build_feature_row(T, 50.0, past, "organic")
        dup = build_feature_row(T, 50.0, past + [(T, 77.0)], "organic")
        np.testing.assert_array_equal(base.values, dup.values)
        self.assertEqual(dup.n_ignored_not_prior, 1)

    def test_features_at_an_earlier_time_ignore_everything_later(self):
        series = [(ago(h), 100.0 - 5 * h) for h in range(10, -1, -1)]   # rising to 100 at T
        t_mid = ago(5)
        mid_hist = [s for s in series]
        a = build_feature_row(t_mid, 75.0, mid_hist, "mixed")
        b = build_feature_row(t_mid, 75.0, [s for s in series if s[0] < t_mid], "mixed")
        np.testing.assert_array_equal(a.values, b.values)

    def test_timezone_of_input_does_not_change_features(self):
        hist_utc = [(ago(1), 40.0)]
        hist_ist = [(ago(1).astimezone(IST), 40.0)]
        a = build_feature_row(T, 50.0, hist_utc, "paper")
        b = build_feature_row(T.astimezone(IST), 50.0, hist_ist, "paper")
        np.testing.assert_array_equal(a.values, b.values)


class CalendarFeatureTests(unittest.TestCase):
    def test_cyclical_encoding_is_on_the_unit_circle(self):
        row = build(history=[(1, 40)])
        self.assertAlmostEqual(col(row, "hour_sin") ** 2 + col(row, "hour_cos") ** 2, 1.0)
        self.assertAlmostEqual(col(row, "dow_sin") ** 2 + col(row, "dow_cos") ** 2, 1.0)

    def test_midnight_and_noon(self):
        midnight = datetime(2025, 3, 5, 0, 0, tzinfo=timezone.utc)
        row = build_feature_row(midnight, 50, [(midnight - timedelta(hours=1), 40)], "plastic")
        self.assertAlmostEqual(col(row, "hour_sin"), 0.0)
        self.assertAlmostEqual(col(row, "hour_cos"), 1.0)
        row = build(history=[(1, 40)])        # 12:00
        self.assertAlmostEqual(col(row, "hour_sin"), 0.0, places=7)
        self.assertAlmostEqual(col(row, "hour_cos"), -1.0)

    def test_day_of_week_differs_between_days(self):
        mon = datetime(2025, 3, 3, 12, 0, tzinfo=timezone.utc)
        sun = datetime(2025, 3, 9, 12, 0, tzinfo=timezone.utc)
        a = build_feature_row(mon, 50, [(mon - timedelta(hours=1), 40)], "plastic")
        b = build_feature_row(sun, 50, [(sun - timedelta(hours=1), 40)], "plastic")
        self.assertAlmostEqual(col(a, "dow_sin"), 0.0)
        self.assertAlmostEqual(col(a, "dow_cos"), 1.0)
        self.assertNotAlmostEqual(col(a, "dow_sin"), col(b, "dow_sin"))

    def test_utc_offset_config_shifts_the_local_hour(self):
        midnight = datetime(2025, 3, 5, 0, 0, tzinfo=timezone.utc)
        cfg = FeatureConfig(utc_offset_minutes=330)               # 05:30 local
        row = build_feature_row(midnight, 50, [(midnight - timedelta(hours=1), 40)], "plastic",
                                config=cfg)
        self.assertAlmostEqual(col(row, "hour_sin"), math.sin(2 * math.pi * 5.5 / 24))


class FeatureConfigTests(unittest.TestCase):
    def test_invalid_configs(self):
        for kwargs in (
            {"windows_hours": ()}, {"windows_hours": (0.0,)}, {"windows_hours": (6.0, 3.0)},
            {"windows_hours": (3.0, 3.0)}, {"windows_hours": (float("nan"),)},
            {"collection_drop_pct": 0.0}, {"min_span_hours": -1.0}, {"utc_offset_minutes": 900},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    FeatureConfig(**kwargs)

    def test_dict_round_trip(self):
        cfg = FeatureConfig(windows_hours=(2.0, 8.0), collection_drop_pct=20.0,
                            min_span_hours=0.5, utc_offset_minutes=330)
        self.assertEqual(FeatureConfig.from_dict(cfg.to_dict()), cfg)


if __name__ == "__main__":
    unittest.main()
