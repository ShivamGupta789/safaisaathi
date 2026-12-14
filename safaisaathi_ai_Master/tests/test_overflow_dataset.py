"""Tests for Step 5 overflow prediction: the deterministic SYNTHETIC dataset.

Needs only numpy (no xgboost, no pydantic). Unittest style: runs under pytest too.
"""
import dataclasses
import math
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from safaisaathi_ai.prediction.overflow.dataset import (
    COLUMNS, DatasetValidationError, ReadingRecord, SyntheticConfig, generate_synthetic_readings,
    load_csv, save_csv, to_columns, validate_records,
)
from safaisaathi_ai.prediction.overflow.features import (
    TEMPERATURE_MAX_C, TEMPERATURE_MIN_C, WASTE_TYPES,
)

SMALL = SyntheticConfig(n_bins=8, n_days=6)
T0 = datetime(2025, 1, 1, tzinfo=timezone.utc)


def rec(bin_id="b1", hours=0, fill=50.0, waste="plastic", temp=30.0, target=10.0):
    return ReadingRecord(bin_id, T0 + timedelta(hours=hours), fill, waste, temp, target)


class DeterminismTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = generate_synthetic_readings(SMALL)

    def test_same_config_same_records(self):
        self.assertEqual(self.records, generate_synthetic_readings(SMALL))

    def test_default_config_is_reproducible(self):
        self.assertEqual(generate_synthetic_readings(), generate_synthetic_readings())

    def test_different_seed_gives_different_data(self):
        other = generate_synthetic_readings(dataclasses.replace(SMALL, seed=SMALL.seed + 1))
        self.assertNotEqual(self.records, other)

    def test_bins_are_independent_of_how_many_bins_are_generated(self):
        fewer = generate_synthetic_readings(dataclasses.replace(SMALL, n_bins=3))
        first_three = [r for r in self.records if r.bin_id in {r.bin_id for r in fewer}]
        self.assertEqual(fewer, first_three)

    def test_config_defaults_use_a_fixed_seed(self):
        self.assertEqual(SyntheticConfig().seed, 42)


class StructureAndRangeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = SyntheticConfig(n_bins=9, n_days=8)
        cls.records = generate_synthetic_readings(cls.cfg)

    def test_expected_columns(self):
        self.assertEqual(COLUMNS, ("bin_id", "timestamp", "fill_pct", "waste_type",
                                   "temperature_c", "hours_to_overflow"))
        cols = to_columns(self.records)
        self.assertEqual(tuple(cols), COLUMNS)
        self.assertTrue(all(len(v) == len(self.records) for v in cols.values()))
        self.assertEqual({f.name for f in dataclasses.fields(ReadingRecord)}, set(COLUMNS))

    def test_row_count_and_bins(self):
        self.assertEqual(len(self.records), self.cfg.n_bins * self.cfg.n_days * 24)
        self.assertEqual(len({r.bin_id for r in self.records}), self.cfg.n_bins)

    def test_valid_ranges(self):
        for r in self.records:
            self.assertTrue(0.0 <= r.fill_pct <= 100.0)
            self.assertIn(r.waste_type, WASTE_TYPES)
            self.assertTrue(0.0 <= r.hours_to_overflow <= self.cfg.horizon_hours)
            if r.temperature_c is not None:
                self.assertTrue(TEMPERATURE_MIN_C <= r.temperature_c <= TEMPERATURE_MAX_C)
            self.assertIsNotNone(r.timestamp.tzinfo)

    def test_passes_its_own_validation(self):
        validate_records(self.records, self.cfg.horizon_hours)

    def test_hourly_regular_timestamps_per_bin(self):
        by_bin = {}
        for r in self.records:
            by_bin.setdefault(r.bin_id, []).append(r.timestamp)
        for times in by_bin.values():
            self.assertEqual(times[0], self.cfg.start)
            self.assertTrue(all(b - a == timedelta(hours=1) for a, b in zip(times, times[1:])))

    def test_all_waste_types_present_with_enough_bins(self):
        recs = generate_synthetic_readings(SyntheticConfig(n_bins=len(WASTE_TYPES), n_days=2))
        self.assertEqual({r.waste_type for r in recs}, set(WASTE_TYPES))

    def test_some_temperatures_are_missing_but_not_all(self):
        missing = sum(r.temperature_c is None for r in self.records)
        self.assertTrue(0 < missing < len(self.records) / 2)

    def test_no_missing_temperatures_when_probability_is_zero(self):
        recs = generate_synthetic_readings(
            dataclasses.replace(SMALL, missing_temperature_prob=0.0))
        self.assertTrue(all(r.temperature_c is not None for r in recs))

    def test_fill_rises_within_a_cycle_and_resets_after_overflow(self):
        resets = 0
        for a, b in zip(self.records, self.records[1:]):
            if a.bin_id != b.bin_id:
                continue
            if b.fill_pct < a.fill_pct - 15:
                resets += 1
                self.assertLess(a.hours_to_overflow, 1.0 + 1e-9)   # the cycle just ended
                self.assertGreater(a.fill_pct, 80.0)
        self.assertGreater(resets, 0)

    def test_target_counts_down_one_hour_per_hour_inside_a_cycle(self):
        horizon = self.cfg.horizon_hours
        checked = 0
        for a, b in zip(self.records, self.records[1:]):
            if a.bin_id != b.bin_id or a.hours_to_overflow >= horizon:
                continue
            if b.hours_to_overflow < a.hours_to_overflow:          # same cycle
                self.assertAlmostEqual(a.hours_to_overflow - b.hours_to_overflow, 1.0, delta=0.002)
                checked += 1
        self.assertGreater(checked, 100)

    def test_target_is_in_the_future_never_zero_or_negative_before_reset(self):
        targets = [r.hours_to_overflow for r in self.records]
        self.assertGreater(min(targets), 0.0)
        self.assertLess(min(targets), 1.0)


class ValidationTests(unittest.TestCase):
    def test_accepts_boundary_values(self):
        validate_records([rec(fill=0.0, target=0.0), rec(hours=1, fill=100.0, target=72.0)])

    def test_rejects_bad_records(self):
        cases = {
            "empty": [],
            "fill_high": [rec(fill=100.5)],
            "fill_low": [rec(fill=-1.0)],
            "fill_nan": [rec(fill=float("nan"))],
            "fill_bool": [rec(fill=True)],
            "waste": [rec(waste="glassy")],
            "temp": [rec(temp=500.0)],
            "temp_nan": [rec(temp=float("nan"))],
            "target_high": [rec(target=72.1)],
            "target_negative": [rec(target=-0.1)],
            "bin_id": [rec(bin_id="  ")],
            "naive_ts": [ReadingRecord("b1", datetime(2025, 1, 1), 5.0, "paper", None, 3.0)],
            "duplicate_ts": [rec(hours=0), rec(hours=0)],
            "unsorted": [rec(hours=2), rec(hours=1)],
        }
        for name, records in cases.items():
            with self.subTest(name):
                with self.assertRaises(DatasetValidationError):
                    validate_records(records)

    def test_missing_temperature_is_valid(self):
        validate_records([rec(temp=None)])

    def test_same_timestamp_in_different_bins_is_fine(self):
        validate_records([rec(bin_id="a"), rec(bin_id="b")])

    def test_horizon_is_respected(self):
        with self.assertRaises(DatasetValidationError):
            validate_records([rec(target=48.5)], horizon_hours=48.0)

    def test_invalid_generator_configs(self):
        for kwargs in (
            {"n_bins": 0}, {"n_days": 0}, {"horizon_hours": 0.0}, {"horizon_hours": float("nan")},
            {"sensor_noise_pct": -1.0}, {"missing_temperature_prob": 1.5},
            {"start": datetime(2025, 1, 1)},
            {"start": datetime(2025, 1, 1, tzinfo=timezone(timedelta(hours=2)))},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    SyntheticConfig(**kwargs)


class CsvTests(unittest.TestCase):
    def test_round_trip_is_lossless(self):
        records = generate_synthetic_readings(SyntheticConfig(n_bins=3, n_days=3))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "synthetic.csv"
            save_csv(records, path)
            self.assertEqual(load_csv(path), records)

    def test_wrong_columns_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            path.write_text("bin_id,fill_pct\nb1,5\n", encoding="utf-8")
            with self.assertRaises(DatasetValidationError):
                load_csv(path)

    def test_bad_values_rejected_with_line_number(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            path.write_text(",".join(COLUMNS) + "\nb1,2025-01-01T00:00:00+00:00,abc,paper,,3.0\n",
                            encoding="utf-8")
            with self.assertRaises(DatasetValidationError) as ctx:
                load_csv(path)
            self.assertIn("line 2", str(ctx.exception))

    def test_loaded_data_is_validated(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            path.write_text(",".join(COLUMNS) + "\nb1,2025-01-01T00:00:00+00:00,150,paper,,3.0\n",
                            encoding="utf-8")
            with self.assertRaises(DatasetValidationError):
                load_csv(path)


if __name__ == "__main__":
    unittest.main()
