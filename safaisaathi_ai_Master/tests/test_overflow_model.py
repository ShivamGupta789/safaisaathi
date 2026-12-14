"""Tests for Step 5 overflow prediction: XGBoost model, persistence, predictor, contracts.

These call the REAL xgboost package (no mocks) on the deterministic SYNTHETIC dataset, so
they require `pip install -r requirements.txt`. They check that the pipeline works; they do
not (and cannot) establish real-world accuracy. Unittest style: runs under pytest too.
"""
import contextlib
import dataclasses
import io
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from pydantic import ValidationError

from safaisaathi_ai.contracts import (
    Bin, FillReading, LatLng, Level, OverflowPredictionResult, ResultEnvelope, WasteClass,
)
from safaisaathi_ai.prediction.overflow import (
    FEATURE_NAMES, MODEL_VERSION, WASTE_TYPES, InsufficientHistoryError, InvalidReadingError,
    OverflowModel, OverflowModelError, OverflowPredictor, RiskThresholds, SyntheticConfig,
    TrainingConfig, XGBoostParams, build_feature_row, generate_synthetic_readings, load_csv, run_training,
    train_overflow_model,
)
from safaisaathi_ai.prediction.overflow import training as training_module
from safaisaathi_ai.prediction.overflow.predictor import SYNTHETIC_MODEL_WARNING
from safaisaathi_ai.priority import BinPriorityInput, PriorityEngine, ScoredItem

NOW = datetime(2025, 2, 10, 9, 0, tzinfo=timezone.utc)
SMALL = TrainingConfig(
    synthetic=SyntheticConfig(n_bins=12, n_days=10),
    params=XGBoostParams(n_estimators=120, learning_rate=0.1, max_depth=4),
)


def readings(bin_id, end_fill, rate_per_h, n=6):
    """n hourly readings ending one hour before NOW, rising at rate_per_h to end_fill."""
    return [FillReading(bin_id=bin_id, timestamp=NOW - timedelta(hours=k),
                        fill_pct=round(end_fill - rate_per_h * (k - 1), 2))
            for k in range(n, 0, -1)]


_TRAINED = {}


def trained():
    """Train the small SYNTHETIC-data model once for the whole module (a few seconds)."""
    if "result" not in _TRAINED:
        records = generate_synthetic_readings(SMALL.synthetic)
        _TRAINED["records"] = records
        _TRAINED["result"] = train_overflow_model(SMALL, records)
    return _TRAINED["records"], _TRAINED["result"]


def feature_row(model, rate):
    """Feature row for a plastic bin at 40 % that has been rising `rate` %/h."""
    hist = [(NOW - timedelta(hours=h), 40.0 - rate * h) for h in (3, 2, 1)]
    return build_feature_row(NOW, 40.0, hist, "plastic", 30.0, model.feature_config).values


class TrainedModelCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records, cls.result = trained()
        cls.model = cls.result.model


class TrainingTests(TrainedModelCase):
    def test_training_succeeds(self):
        self.assertTrue(self.model.is_fitted)
        self.assertEqual(set(self.result.metrics), {"train", "validation", "test"})
        for split, m in self.result.metrics.items():
            self.assertEqual(set(m), {"mae_hours", "rmse_hours", "r2"}, split)
            for name in ("mae_hours", "rmse_hours", "r2"):
                self.assertTrue(np.isfinite(m[name]), (split, name))
            self.assertGreaterEqual(m["rmse_hours"], m["mae_hours"])

    def test_learns_something_on_held_out_bins(self):
        test, base = self.result.metrics["test"], self.result.baseline_metrics["test"]
        self.assertLess(test["mae_hours"], 0.7 * base["mae_hours"])
        self.assertGreater(test["r2"], 0.5)
        val, vbase = self.result.metrics["validation"], self.result.baseline_metrics["validation"]
        self.assertLess(val["mae_hours"], vbase["mae_hours"])

    def test_no_accuracy_percentage_or_confidence_is_reported(self):
        text = json.dumps(self.model.metadata()).lower()
        for banned in ("accuracy", "confidence"):
            self.assertNotIn(banned, text)

    def test_split_is_by_bin_and_recorded(self):
        info = self.model.training_info
        bins = info["split_bins"]
        train, val, test = set(bins["train"]), set(bins["validation"]), set(bins["test"])
        self.assertFalse(train & val or train & test or val & test)
        self.assertEqual(len(train | val | test), SMALL.synthetic.n_bins)
        self.assertEqual(info["data"], "synthetic")
        self.assertEqual(sum(info["n_examples"].values()),
                         len(self.records) - self.result.n_skipped_insufficient_history)

    def test_training_is_deterministic(self):
        again = train_overflow_model(SMALL, self.records)
        self.assertEqual(again.metrics, self.result.metrics)
        X = np.vstack([feature_row(self.model, r) for r in (2.0, 5.0, 9.0)])
        np.testing.assert_array_equal(again.model.predict(X), self.model.predict(X))

    def test_invalid_records_are_rejected_before_training(self):
        bad = list(self.records)
        bad[3] = dataclasses.replace(bad[3], fill_pct=140.0)
        with self.assertRaises(ValueError):
            train_overflow_model(SMALL, bad)


class PredictionOutputTests(TrainedModelCase):
    def test_output_shape_type_and_range(self):
        X = self.model.predict(np.vstack([feature_row(self.model, r) for r in (1, 4, 8)]))
        self.assertEqual(X.shape, (3,))
        self.assertEqual(X.dtype, np.float64)
        self.assertTrue(np.all(X >= 0.0) and np.all(X <= self.model.horizon_hours))

    def test_nan_features_are_accepted_as_missing(self):
        row = feature_row(self.model, 3.0)
        row[FEATURE_NAMES.index("temperature_c")] = np.nan
        out = self.model.predict(row.reshape(1, -1))
        self.assertTrue(np.isfinite(out).all())

    def test_wrong_feature_count_is_rejected(self):
        with self.assertRaises(ValueError):
            self.model.predict(np.zeros((2, len(FEATURE_NAMES) - 1)))
        with self.assertRaises(ValueError):
            self.model.predict(np.zeros(len(FEATURE_NAMES)))            # 1-D

    def test_predict_before_fit_raises(self):
        with self.assertRaises(OverflowModelError):
            OverflowModel().predict(np.zeros((1, len(FEATURE_NAMES))))

    def test_fit_input_validation(self):
        n = len(FEATURE_NAMES)
        for X, y in ((np.zeros((0, n)), np.zeros(0)), (np.zeros((3, n - 1)), np.zeros(3)),
                     (np.zeros((3, n)), np.zeros(2)), (np.zeros((3, n)), np.array([1, np.nan, 2])),
                     (np.full((3, n), np.inf), np.zeros(3))):
            with self.subTest(X=X.shape, y=y.shape):
                with self.assertRaises(ValueError):
                    OverflowModel().fit(X, y)

    def test_invalid_horizon(self):
        for h in (0.0, -1.0, float("nan")):
            with self.assertRaises(ValueError):
                OverflowModel(horizon_hours=h)


class PersistenceTests(TrainedModelCase):
    def test_save_writes_model_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = self.model.save(Path(tmp) / "m")
            self.assertTrue((out / "model.json").is_file())
            meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["schema_version"], 1)
        self.assertEqual(meta["model_version"], MODEL_VERSION)
        self.assertEqual(meta["model_type"], "xgboost.XGBRegressor")
        self.assertTrue(meta["trained_on_synthetic_data"])
        self.assertEqual(meta["feature_names"], list(FEATURE_NAMES))
        self.assertEqual(meta["horizon_hours"], 72.0)
        self.assertEqual(meta["params"]["seed"], 42)
        self.assertIn("SYNTHETIC", meta["disclaimer"])
        self.assertIsInstance(meta["xgboost_version"], str)

    def test_metadata_is_strict_json(self):
        def refuse(c):
            raise ValueError(f"non-standard JSON constant {c}")
        with tempfile.TemporaryDirectory() as tmp:
            out = self.model.save(tmp)
            json.loads((out / "metadata.json").read_text(encoding="utf-8"), parse_constant=refuse)

    def test_load_gives_identical_predictions(self):
        X = np.vstack([feature_row(self.model, r) for r in (0.5, 2.0, 4.0, 7.0)])
        with tempfile.TemporaryDirectory() as tmp:
            self.model.save(tmp)
            loaded = OverflowModel.load(tmp)
        self.assertTrue(loaded.is_fitted)
        np.testing.assert_allclose(loaded.predict(X), self.model.predict(X), rtol=1e-6, atol=1e-6)
        self.assertEqual(loaded.feature_names, self.model.feature_names)
        self.assertEqual(loaded.feature_config, self.model.feature_config)
        self.assertEqual(loaded.horizon_hours, self.model.horizon_hours)
        self.assertEqual(loaded.params, self.model.params)
        self.assertEqual(loaded.training_info["metrics"].keys(), {"train", "validation", "test"})

    def test_predictor_gives_the_same_result_after_save_and_load(self):
        kwargs = dict(bin_id="b1", timestamp=NOW, fill_pct=64.0, history=readings("b1", 61, 3),
                      waste_type="organic", temperature_c=31.0)
        before = OverflowPredictor(self.model).predict(**kwargs)
        with tempfile.TemporaryDirectory() as tmp:
            self.model.save(tmp)
            after = OverflowPredictor.load(tmp).predict(**kwargs)
        self.assertAlmostEqual(before.hours_to_full, after.hours_to_full, places=4)
        self.assertEqual(before.risk_level, after.risk_level)

    def test_load_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(OverflowModelError):
                OverflowModel.load(Path(tmp) / "nope")
            self.model.save(tmp)
            meta_path, model_path = Path(tmp) / "metadata.json", Path(tmp) / "model.json"
            good_meta, good_model = meta_path.read_text(), model_path.read_bytes()

            meta_path.write_text("{ not json", encoding="utf-8")
            with self.assertRaises(OverflowModelError):
                OverflowModel.load(tmp)

            for mutate in (lambda m: m.update(schema_version=99),
                           lambda m: m.update(feature_names=m["feature_names"][:-1]),
                           lambda m: m.pop("params"),
                           lambda m: m.update(horizon_hours="soon")):
                broken = json.loads(good_meta)
                mutate(broken)
                meta_path.write_text(json.dumps(broken), encoding="utf-8")
                with self.assertRaises(OverflowModelError):
                    OverflowModel.load(tmp)

            meta_path.write_text(good_meta, encoding="utf-8")
            model_path.write_bytes(b"this is not an xgboost model")
            with self.assertRaises(OverflowModelError):
                OverflowModel.load(tmp)
            model_path.write_bytes(good_model)
            OverflowModel.load(tmp)                      # restored files load again

    def test_cannot_save_an_unfitted_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(OverflowModelError):
                OverflowModel().save(tmp)


class RiskThresholdTests(unittest.TestCase):
    def test_boundaries(self):
        t = RiskThresholds()
        self.assertEqual(t.level(0.0), Level.HIGH)
        self.assertEqual(t.level(5.99), Level.HIGH)
        self.assertEqual(t.level(6.0), Level.MEDIUM)
        self.assertEqual(t.level(23.99), Level.MEDIUM)
        self.assertEqual(t.level(24.0), Level.LOW)
        self.assertEqual(t.level(72.0), Level.LOW)

    def test_invalid_thresholds(self):
        for kw in ({"high_below_hours": 0.0}, {"high_below_hours": 30.0},
                   {"high_below_hours": 6.0, "medium_below_hours": 6.0},
                   {"medium_below_hours": float("nan")}):
            with self.assertRaises(ValueError):
                RiskThresholds(**kw)


class PredictorTests(TrainedModelCase):
    def setUp(self):
        self.predictor = OverflowPredictor(self.model)

    def predict(self, **over):
        kw = dict(bin_id="b1", timestamp=NOW, fill_pct=64.0, history=readings("b1", 61, 3),
                  waste_type="organic", temperature_c=31.0)
        kw.update(over)
        return self.predictor.predict(**kw)

    def test_returns_the_shared_contract(self):
        res = self.predict()
        self.assertIsInstance(res, OverflowPredictionResult)
        self.assertEqual(res.bin_id, "b1")
        self.assertIsNone(res.overflow_probability)
        self.assertEqual(res.horizon_hours, 72.0)
        self.assertTrue(0.0 <= res.hours_to_full <= 72.0)
        self.assertEqual(res.risk_level, RiskThresholds().level(res.hours_to_full))
        again = OverflowPredictionResult.model_validate(res.model_dump())
        self.assertEqual(again, res)
        self.assertEqual(OverflowPredictionResult.model_validate_json(res.model_dump_json()), res)

    def test_fuller_faster_bin_is_predicted_to_overflow_sooner(self):
        near = self.predict(fill_pct=95.0, history=readings("b1", 92, 3))
        far = self.predict(fill_pct=20.0, history=readings("b1", 17, 3))
        self.assertLess(near.hours_to_full, far.hours_to_full)
        self.assertLess(near.hours_to_full, 24.0)

    def test_is_deterministic(self):
        self.assertEqual(self.predict(), self.predict())

    def test_accepts_tuples_enums_and_missing_temperature(self):
        hist = [(r.timestamp, r.fill_pct) for r in readings("b1", 61, 3)]
        res = self.predict(history=hist, waste_type=WasteClass.ORGANIC, temperature_c=None)
        self.assertIsInstance(res, OverflowPredictionResult)

    def test_every_waste_type_is_supported(self):
        for w in WASTE_TYPES:
            self.assertIsInstance(self.predict(waste_type=w), OverflowPredictionResult)

    def test_boundary_fill_values(self):
        for fill, prev in ((100.0, 98.0), (0.0, 0.0)):
            with self.subTest(fill=fill):
                res = self.predict(fill_pct=fill, history=readings("b1", prev, 0.0 if fill == 0 else 1))
                self.assertTrue(0.0 <= res.hours_to_full <= 72.0)

    def test_future_readings_are_ignored_and_reported(self):
        base = self.predictor.predict_envelope(
            bin_id="b1", timestamp=NOW, fill_pct=64.0, history=readings("b1", 61, 3),
            waste_type="organic", temperature_c=31.0)
        future = [FillReading(bin_id="b1", timestamp=NOW + timedelta(hours=h), fill_pct=f)
                  for h, f in ((1, 99.0), (2, 5.0))]
        polluted = self.predictor.predict_envelope(
            bin_id="b1", timestamp=NOW, fill_pct=64.0,
            history=readings("b1", 61, 3) + future, waste_type="organic", temperature_c=31.0)
        self.assertEqual(base.data.hours_to_full, polluted.data.hours_to_full)
        self.assertTrue(any("ignored 2 history" in w for w in polluted.warnings))
        self.assertFalse(any("ignored" in w for w in base.warnings))

    def test_emptied_bin_uses_only_readings_since_emptying(self):
        hist = [FillReading(bin_id="b1", timestamp=NOW - timedelta(hours=h), fill_pct=f)
                for h, f in ((4, 91.0), (3, 96.0), (2, 4.0), (1, 9.0))]
        env = self.predictor.predict_envelope(
            bin_id="b1", timestamp=NOW, fill_pct=14.0, history=hist, waste_type="plastic",
            temperature_c=30.0)
        self.assertTrue(any("emptied" in w for w in env.warnings))

    def test_invalid_input_raises_clear_errors(self):
        cases = {
            "fill_high": dict(fill_pct=101.0), "fill_negative": dict(fill_pct=-5.0),
            "fill_nan": dict(fill_pct=float("nan")), "fill_text": dict(fill_pct="full"),
            "naive_ts": dict(timestamp=datetime(2025, 2, 10, 9, 0)),
            "text_ts": dict(timestamp="2025-02-10T09:00:00Z"),
            "waste": dict(waste_type="radioactive"), "waste_none": dict(waste_type=None),
            "temperature": dict(temperature_c=900.0),
            "bin_empty": dict(bin_id="  "), "bin_none": dict(bin_id=None),
            "other_bin_history": dict(history=readings("other", 61, 3)),
            "bad_history_fill": dict(history=[(NOW - timedelta(hours=1), 250.0)]),
        }
        for name, over in cases.items():
            with self.subTest(name):
                with self.assertRaises(InvalidReadingError):
                    self.predict(**over)

    def test_missing_or_insufficient_history_raises_without_inventing_any(self):
        for name, hist in (("none", None), ("empty", []),
                           ("too_close", [(NOW - timedelta(minutes=5), 63.0)]),
                           ("stale", [(NOW - timedelta(hours=48), 10.0)])):
            with self.subTest(name):
                with self.assertRaises(InsufficientHistoryError):
                    self.predict(history=hist)

    def test_missing_required_arguments(self):
        with self.assertRaises(TypeError):
            self.predictor.predict(bin_id="b1", timestamp=NOW, fill_pct=50.0)   # no history/waste

    def test_try_predict(self):
        kw = dict(bin_id="b1", timestamp=NOW, fill_pct=64.0, history=readings("b1", 61, 3),
                  waste_type="organic")
        res, why = self.predictor.try_predict(**kw)
        self.assertIsInstance(res, OverflowPredictionResult)
        self.assertIsNone(why)
        res, why = self.predictor.try_predict(**{**kw, "history": None})
        self.assertIsNone(res)
        self.assertIn("history", why)
        res, why = self.predictor.try_predict(**{**kw, "fill_pct": 400.0})
        self.assertIsNone(res)
        self.assertIn("fill_pct", why)

    def test_envelope_carries_model_version_and_synthetic_warning(self):
        when = datetime(2025, 2, 10, 9, 5, tzinfo=timezone.utc)
        env = self.predictor.predict_envelope(
            bin_id="b1", timestamp=NOW, fill_pct=64.0, history=readings("b1", 61, 3),
            waste_type="organic", generated_at=when)
        self.assertEqual(env.model_version, MODEL_VERSION)
        self.assertEqual(env.generated_at, when)
        self.assertIn("b1", env.request_id)
        self.assertIn(SYNTHETIC_MODEL_WARNING, env.warnings)
        self.assertTrue(any("temperature" in w for w in env.warnings))
        again = ResultEnvelope[OverflowPredictionResult].model_validate_json(env.model_dump_json())
        self.assertEqual(again, env)
        named = self.predictor.predict_envelope(
            bin_id="b1", timestamp=NOW, fill_pct=64.0, history=readings("b1", 61, 3),
            waste_type="organic", temperature_c=30.0, request_id="req-7")
        self.assertEqual(named.request_id, "req-7")

    def test_predictor_needs_a_fitted_model(self):
        with self.assertRaises(ValueError):
            OverflowPredictor(OverflowModel())

    def test_default_load_without_a_trained_model_fails_clearly(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(OverflowModelError) as ctx:
                OverflowPredictor.load(Path(tmp))
            self.assertIn("train", str(ctx.exception))


class PipelineScriptTests(unittest.TestCase):
    def test_cli_trains_saves_and_the_saved_model_predicts(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, csv_path = Path(tmp) / "model", Path(tmp) / "data" / "synthetic.csv"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = training_module.main(["--output-dir", str(out), "--n-bins", "8",
                                             "--n-days", "6", "--save-dataset", str(csv_path)])
            self.assertEqual(code, 0)
            self.assertIn("SYNTHETIC", buf.getvalue())
            self.assertTrue((out / "model.json").is_file())
            self.assertTrue(csv_path.is_file())
            res = OverflowPredictor.load(out).predict(
                bin_id="b1", timestamp=NOW, fill_pct=64.0, history=readings("b1", 61, 3),
                waste_type="mixed")
            self.assertIsInstance(res, OverflowPredictionResult)

    def test_training_from_a_saved_dataset_matches_training_from_scratch(self):
        cfg = TrainingConfig(synthetic=SyntheticConfig(n_bins=6, n_days=5),
                             params=XGBoostParams(n_estimators=40))
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "d.csv"
            fresh = run_training(Path(tmp) / "a", cfg, save_dataset_to=csv_path)
            from_csv = run_training(Path(tmp) / "b", cfg, dataset_csv=csv_path)
            self.assertEqual(len(load_csv(csv_path)), 6 * 5 * 24)
        self.assertEqual(fresh.metrics, from_csv.metrics)


class ContractIntegrationTests(unittest.TestCase):
    def test_waste_types_match_the_shared_waste_classes(self):
        self.assertEqual(list(WASTE_TYPES), [w.value for w in WasteClass])

    def test_probability_is_optional_for_regression_outputs(self):
        res = OverflowPredictionResult(bin_id="b1", horizon_hours=72, risk_level="low")
        self.assertIsNone(res.overflow_probability)
        self.assertIsNone(res.hours_to_full)
        full = OverflowPredictionResult(bin_id="b1", overflow_probability=0.4, horizon_hours=6,
                                        risk_level="medium", hours_to_full=3.5)
        self.assertEqual(full.overflow_probability, 0.4)

    def test_existing_contract_rules_still_hold(self):
        ok = dict(bin_id="b1", horizon_hours=6, risk_level="low")
        for bad in ({"overflow_probability": 1.2}, {"overflow_probability": -0.1},
                    {"risk_level": "urgent"}, {"hours_to_full": -1.0}, {"horizon_hours": 0},
                    {"surprise": 1}, {"bin_id": ""}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValidationError):
                    OverflowPredictionResult(**{**ok, **bad})
        for missing in ("bin_id", "horizon_hours", "risk_level"):
            with self.assertRaises(ValidationError):
                OverflowPredictionResult(**{k: v for k, v in ok.items() if k != missing})

    def test_priority_engine_treats_a_missing_probability_as_a_missing_factor(self):
        engine = PriorityEngine()
        loc = LatLng(lat=19.07, lng=72.87)

        def item(overflow):
            return BinPriorityInput(
                bin=Bin(bin_id="b1", location=loc, capacity_l=240.0, zone_type="park"),
                fill_readings=[FillReading(bin_id="b1", timestamp=NOW, fill_pct=60.0)],
                overflow=overflow, waste_class=WasteClass.PLASTIC)

        none_result = OverflowPredictionResult(bin_id="b1", horizon_hours=72, risk_level="medium",
                                               hours_to_full=12.0)
        without = engine.score_bin(item(None), NOW)
        regression = engine.score_bin(item(none_result), NOW)
        self.assertIn("overflow_risk", without.missing_factors)
        self.assertIn("overflow_risk", regression.missing_factors)
        self.assertEqual(without.score, regression.score)
        with_prob = engine.score_bin(item(OverflowPredictionResult(
            bin_id="b1", overflow_probability=0.9, horizon_hours=6, risk_level="high")), NOW)
        self.assertNotIn("overflow_risk", with_prob.missing_factors)

    def test_a_real_prediction_can_be_handed_to_the_priority_engine(self):
        result = train_overflow_model(
            TrainingConfig(synthetic=SyntheticConfig(n_bins=6, n_days=5),
                           params=XGBoostParams(n_estimators=30)))
        res = OverflowPredictor(result.model).predict(
            bin_id="b1", timestamp=NOW, fill_pct=64.0, history=readings("b1", 61, 3),
            waste_type="plastic")
        scored = PriorityEngine().score_bin(
            BinPriorityInput(
                bin=Bin(bin_id="b1", location=LatLng(lat=19.07, lng=72.87), capacity_l=240.0,
                        zone_type="park"),
                fill_readings=[FillReading(bin_id="b1", timestamp=NOW, fill_pct=64.0)],
                overflow=res, waste_class=WasteClass.PLASTIC), NOW)
        self.assertIsInstance(scored, ScoredItem)
        self.assertEqual(scored.item_id, "b1")


if __name__ == "__main__":
    unittest.main()
