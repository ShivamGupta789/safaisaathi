"""Unit and integration tests for SafaiSaathi Waste Image Classification.

Tests are partitioned into:
1. Image preprocessing and validation (handles missing, corrupt, empty, and multiple input types)
2. Class mapping and aggregation (all 7 canonical classes, 12 YOLO classes, hazard flagging)
3. Mock backend and offline service execution (deterministic, database-free, backend-free)
4. Real pretrained YOLO model verification (clearly distinguished from mocked tests)
"""
import io
from pathlib import Path
import unittest

from PIL import Image
import numpy as np
import pytest

from safaisaathi_ai.classification import (
    BaseClassifierBackend,
    ClassMapper,
    ClassificationError,
    ImageLoadError,
    InferenceError,
    InvalidImageError,
    MockClassificationBackend,
    ModelLoadError,
    RawDetection,
    RawInferenceResult,
    WasteClassifier,
    YOLOClassificationBackend,
    load_and_preprocess_image,
)
from safaisaathi_ai.contracts.common import ResultEnvelope, WasteClass
from safaisaathi_ai.contracts.outputs import BoundingBox, ClassificationResult, Detection

FIXTURES_DIR = Path("data/mock/images")
PRETRAINED_MODEL_PATH = Path("models_store/pretrained/yolov8n-waste-12cls-best.pt")


# ============================================================================
# 1. Image Preprocessing & Input Validation Tests
# ============================================================================
class TestImagePreprocessing(unittest.TestCase):
    def test_load_from_filepath_valid(self):
        img_path = FIXTURES_DIR / "mock_plastic.jpg"
        img = load_and_preprocess_image(str(img_path))
        self.assertIsInstance(img, Image.Image)
        self.assertEqual(img.mode, "RGB")
        self.assertEqual(img.size, (320, 240))

    def test_load_from_pathlib_valid(self):
        img_path = FIXTURES_DIR / "mock_paper.png"
        img = load_and_preprocess_image(img_path)
        self.assertEqual(img.mode, "RGB")
        self.assertEqual(img.size, (300, 300))

    def test_load_from_bytes_valid(self):
        img_path = FIXTURES_DIR / "mock_battery.jpg"
        with open(img_path, "rb") as f:
            raw_bytes = f.read()
        img = load_and_preprocess_image(raw_bytes)
        self.assertIsInstance(img, Image.Image)
        self.assertEqual(img.mode, "RGB")

    def test_load_from_pil_image(self):
        raw_pil = Image.new("RGBA", (100, 100), color=(255, 0, 0, 128))
        img = load_and_preprocess_image(raw_pil)
        self.assertEqual(img.mode, "RGB")
        self.assertEqual(img.size, (100, 100))

    def test_load_from_numpy_array_uint8(self):
        arr = np.zeros((120, 160, 3), dtype=np.uint8)
        arr[:, :] = [100, 150, 200]
        img = load_and_preprocess_image(arr)
        self.assertEqual(img.mode, "RGB")
        self.assertEqual(img.size, (160, 120))

    def test_load_from_numpy_array_float(self):
        arr = np.ones((80, 80, 3), dtype=np.float32) * 0.5
        img = load_and_preprocess_image(arr)
        self.assertEqual(img.mode, "RGB")
        self.assertEqual(img.size, (80, 80))

    def test_load_with_target_size(self):
        img_path = FIXTURES_DIR / "mock_plastic.jpg"
        img = load_and_preprocess_image(img_path, target_size=(128, 128))
        self.assertEqual(img.size, (128, 128))

    def test_missing_file_raises_image_load_error(self):
        missing_path = FIXTURES_DIR / "non_existent_image_12345.jpg"
        with self.assertRaises(ImageLoadError):
            load_and_preprocess_image(missing_path)

    def test_empty_file_raises_invalid_image_error(self):
        empty_path = FIXTURES_DIR / "empty_image.jpg"
        with self.assertRaises(InvalidImageError):
            load_and_preprocess_image(empty_path)

    def test_empty_bytes_raises_invalid_image_error(self):
        with self.assertRaises(InvalidImageError):
            load_and_preprocess_image(b"")

    def test_corrupt_file_raises_invalid_image_error(self):
        corrupt_path = FIXTURES_DIR / "corrupt_image.jpg"
        with self.assertRaises(InvalidImageError):
            load_and_preprocess_image(corrupt_path)

    def test_none_source_raises_invalid_image_error(self):
        with self.assertRaises(InvalidImageError):
            load_and_preprocess_image(None)  # type: ignore

    def test_unsupported_type_raises_invalid_image_error(self):
        with self.assertRaises(InvalidImageError):
            load_and_preprocess_image(12345)  # type: ignore

    def test_too_small_dimensions_raises_invalid_image_error(self):
        tiny_img = Image.new("RGB", (4, 4))
        with self.assertRaises(InvalidImageError):
            load_and_preprocess_image(tiny_img, min_dimension=10)


# ============================================================================
# 2. Class Mapping and Aggregation Tests
# ============================================================================
class TestClassMapping(unittest.TestCase):
    def setUp(self):
        self.mapper = ClassMapper(version="test_v1")

    def test_all_canonical_classes_supported(self):
        expected = {"plastic", "paper", "glass", "metal", "organic", "e-waste", "mixed"}
        actual = {wc.value for wc in WasteClass}
        self.assertEqual(actual, expected)

    def test_map_raw_yolo_labels_to_canonical(self):
        # 12 YOLO classes -> canonical classes
        mappings = {
            "battery": WasteClass.E_WASTE,
            "biological": WasteClass.ORGANIC,
            "brown-glass": WasteClass.GLASS,
            "cardboard": WasteClass.PAPER,
            "clothes": WasteClass.MIXED,
            "green-glass": WasteClass.GLASS,
            "metal": WasteClass.METAL,
            "paper": WasteClass.PAPER,
            "plastic": WasteClass.PLASTIC,
            "shoes": WasteClass.MIXED,
            "trash": WasteClass.MIXED,
            "white-glass": WasteClass.GLASS,
        }
        for raw, expected in mappings.items():
            self.assertEqual(self.mapper.map_raw_label(raw), expected, f"Failed for {raw}")

    def test_hazard_classes_flagging(self):
        self.assertTrue(self.mapper.is_hazard("battery"))
        self.assertTrue(self.mapper.is_hazard("e-waste"))
        self.assertTrue(self.mapper.is_hazard("electronic waste"))
        self.assertTrue(self.mapper.is_hazard("medical waste"))
        self.assertFalse(self.mapper.is_hazard("plastic"))
        self.assertFalse(self.mapper.is_hazard("paper"))
        self.assertFalse(self.mapper.is_hazard("glass"))

    def test_unknown_label_falls_back_to_mixed(self):
        self.assertEqual(self.mapper.map_raw_label("unknown_extraterrestrial_debris"), WasteClass.MIXED)

    def test_to_detection_bounding_box_ordered(self):
        raw = RawDetection(raw_label="plastic", confidence=0.85, bbox=(100.0, 150.0, 50.0, 80.0))
        det = self.mapper.to_detection(raw)
        self.assertIsNotNone(det.bbox)
        assert det.bbox is not None
        self.assertEqual(det.bbox.x_min, 50.0)
        self.assertEqual(det.bbox.x_max, 100.0)
        self.assertEqual(det.bbox.y_min, 80.0)
        self.assertEqual(det.bbox.y_max, 150.0)

    def test_empty_raw_detections_returns_fallback_result(self):
        res = self.mapper.aggregate_classification([], model_name="test_model")
        self.assertEqual(res.label, WasteClass.MIXED)
        self.assertEqual(res.confidence, 0.0)
        self.assertTrue(res.used_fallback)
        self.assertFalse(res.hazard_flag)
        self.assertEqual(res.detections, [])

    def test_single_detection_aggregation(self):
        raws = [RawDetection(raw_label="plastic", confidence=0.89, bbox=(10, 10, 100, 100))]
        res = self.mapper.aggregate_classification(raws, model_name="test_model")
        self.assertEqual(res.label, WasteClass.PLASTIC)
        self.assertEqual(res.confidence, 0.89)
        self.assertEqual(res.raw_label, "plastic")
        self.assertFalse(res.hazard_flag)
        self.assertFalse(res.used_fallback)
        self.assertEqual(len(res.detections), 1)

    def test_hazard_flag_propagation(self):
        raws = [
            RawDetection(raw_label="plastic", confidence=0.70, bbox=(10, 10, 50, 50)),
            RawDetection(raw_label="battery", confidence=0.85, bbox=(60, 60, 120, 120)),
        ]
        res = self.mapper.aggregate_classification(raws, model_name="test_model")
        self.assertTrue(res.hazard_flag)

    def test_multiple_competing_classes_marked_mixed(self):
        raws = [
            RawDetection(raw_label="plastic", confidence=0.72, bbox=(10, 10, 50, 50)),
            RawDetection(raw_label="biological", confidence=0.70, bbox=(60, 60, 120, 120)),
        ]
        res = self.mapper.aggregate_classification(raws, model_name="test_model")
        self.assertEqual(res.label, WasteClass.MIXED)
        self.assertIsNone(res.raw_label)


# ============================================================================
# 3. Mock Backend & Service Offline Tests (No External Model Needed)
# ============================================================================
class TestMockBackendAndService(unittest.TestCase):
    def test_mock_backend_default_prediction(self):
        backend = MockClassificationBackend(default_label="metal", default_confidence=0.91)
        self.assertTrue(backend.is_available())
        img = Image.new("RGB", (200, 200))
        raw = backend.predict(img)
        self.assertEqual(len(raw.detections), 1)
        self.assertEqual(raw.detections[0].raw_label, "metal")
        self.assertEqual(raw.detections[0].confidence, 0.91)
        self.assertIsNotNone(raw.detections[0].bbox)

    def test_mock_backend_custom_fixed_detections(self):
        fixed = [
            RawDetection(raw_label="cardboard", confidence=0.88, bbox=(10, 20, 100, 120)),
            RawDetection(raw_label="white-glass", confidence=0.45, bbox=(110, 30, 180, 90)),
        ]
        backend = MockClassificationBackend(fixed_detections=fixed)
        img = Image.new("RGB", (200, 200))
        raw = backend.predict(img, conf_threshold=0.50)
        # 0.45 confidence is filtered out
        self.assertEqual(len(raw.detections), 1)
        self.assertEqual(raw.detections[0].raw_label, "cardboard")

    def test_mock_backend_simulate_failure(self):
        backend = MockClassificationBackend(simulate_failure=True)
        img = Image.new("RGB", (100, 100))
        with self.assertRaises(InferenceError):
            backend.predict(img)

    def test_waste_classifier_with_mock_backend(self):
        backend = MockClassificationBackend(default_label="plastic", default_confidence=0.95)
        classifier = WasteClassifier(backend=backend)
        self.assertTrue(classifier.is_ready())
        self.assertIn("plastic", classifier.get_supported_classes())

        res = classifier.classify(FIXTURES_DIR / "mock_plastic.jpg")
        self.assertIsInstance(res, ClassificationResult)
        self.assertEqual(res.label, WasteClass.PLASTIC)
        self.assertEqual(res.confidence, 0.95)
        self.assertFalse(res.hazard_flag)
        self.assertEqual(len(res.detections), 1)

    def test_classifier_all_canonical_classes_via_mock(self):
        """Verifies each of the 7 required waste classes produces valid ClassificationResults."""
        class_samples = [
            ("plastic", WasteClass.PLASTIC, False),
            ("cardboard", WasteClass.PAPER, False),
            ("green-glass", WasteClass.GLASS, False),
            ("metal", WasteClass.METAL, False),
            ("biological", WasteClass.ORGANIC, False),
            ("battery", WasteClass.E_WASTE, True),
            ("trash", WasteClass.MIXED, False),
        ]
        img = Image.new("RGB", (150, 150), color=(100, 100, 100))
        for raw_name, expected_class, expected_hazard in class_samples:
            backend = MockClassificationBackend(default_label=raw_name, default_confidence=0.88)
            classifier = WasteClassifier(backend=backend)
            result = classifier.classify(img)
            self.assertEqual(result.label, expected_class, f"Failed for {raw_name}")
            self.assertEqual(result.hazard_flag, expected_hazard, f"Hazard mismatch for {raw_name}")
            self.assertGreater(result.confidence, 0.0)

    def test_classifier_result_envelope(self):
        backend = MockClassificationBackend(default_label="battery", default_confidence=0.92)
        classifier = WasteClassifier(backend=backend)
        img = Image.new("RGB", (150, 150))
        envelope = classifier.classify_with_envelope(img, request_id="custom_req_001")

        self.assertIsInstance(envelope, ResultEnvelope)
        self.assertEqual(envelope.request_id, "custom_req_001")
        self.assertEqual(envelope.data.label, WasteClass.E_WASTE)
        self.assertTrue(envelope.data.hazard_flag)
        self.assertTrue(any("Hazardous" in w for w in envelope.warnings))

    def test_classifier_fallback_envelope_warnings(self):
        backend = MockClassificationBackend(fixed_detections=[])
        classifier = WasteClassifier(backend=backend)
        img = Image.new("RGB", (100, 100))
        envelope = classifier.classify_with_envelope(img)
        self.assertTrue(envelope.data.used_fallback)
        self.assertEqual(envelope.data.label, WasteClass.MIXED)
        self.assertTrue(any("fallback" in w for w in envelope.warnings))

    def test_classifier_handles_missing_image(self):
        classifier = WasteClassifier(backend="mock")
        with self.assertRaises(ImageLoadError):
            classifier.classify(FIXTURES_DIR / "does_not_exist.png")

    def test_classifier_handles_corrupt_image(self):
        classifier = WasteClassifier(backend="mock")
        with self.assertRaises(InvalidImageError):
            classifier.classify(FIXTURES_DIR / "corrupt_image.jpg")

    def test_classifier_handles_empty_image(self):
        classifier = WasteClassifier(backend="mock")
        with self.assertRaises(InvalidImageError):
            classifier.classify(FIXTURES_DIR / "empty_image.jpg")

    def test_classifier_handles_inference_failure(self):
        backend = MockClassificationBackend(simulate_failure=True)
        classifier = WasteClassifier(backend=backend)
        img = Image.new("RGB", (100, 100))
        with self.assertRaises(InferenceError):
            classifier.classify(img)


# ============================================================================
# 4. Real Pretrained YOLO Model Verification (Live Integration Tests)
# ============================================================================
class TestRealPretrainedYOLOModel(unittest.TestCase):
    """Integration test suite executing inference against the downloaded YOLOv8 model weights."""

    @classmethod
    def setUpClass(cls):
        try:
            import ultralytics  # noqa: F401
            cls.ultralytics_available = True
        except ImportError:
            cls.ultralytics_available = False

        cls.weights_exist = PRETRAINED_MODEL_PATH.exists() and PRETRAINED_MODEL_PATH.stat().st_size > 0

    def setUp(self):
        if not (self.ultralytics_available and self.weights_exist):
            self.skipTest(
                f"Real YOLO model test skipped: ultralytics_installed={self.ultralytics_available}, "
                f"weights_present={self.weights_exist}"
            )

    def test_yolo_backend_availability(self):
        backend = YOLOClassificationBackend(weights_path=PRETRAINED_MODEL_PATH, device="cpu")
        self.assertTrue(backend.is_available())
        self.assertEqual(backend.model_name, "yolov8n-waste-12cls-best")

    def test_yolo_weights_loaded_correctly(self):
        from ultralytics import YOLO
        model = YOLO(str(PRETRAINED_MODEL_PATH))
        self.assertEqual(model.task, "detect")
        self.assertIn(0, model.names)
        self.assertEqual(model.names[0], "battery")
        self.assertIn("plastic", model.names.values())
        self.assertIn("biological", model.names.values())

    def test_real_model_inference_on_mock_image(self):
        classifier = WasteClassifier(
            weights_path=PRETRAINED_MODEL_PATH,
            device="cpu",
            confidence_threshold=0.20,
        )
        self.assertTrue(classifier.is_ready())

        # Test on the generated plastic mock image
        img_path = FIXTURES_DIR / "mock_plastic.jpg"
        result = classifier.classify(img_path)

        self.assertIsInstance(result, ClassificationResult)
        self.assertIsInstance(result.label, WasteClass)
        self.assertGreaterEqual(result.confidence, 0.0)
        self.assertLessEqual(result.confidence, 1.0)
        self.assertEqual(result.model_name, "yolov8n-waste-12cls-best")
        self.assertIsInstance(result.detections, list)

        if result.detections:
            det = result.detections[0]
            self.assertIsInstance(det, Detection)
            self.assertIsInstance(det.mapped_label, WasteClass)
            if det.bbox is not None:
                self.assertIsInstance(det.bbox, BoundingBox)
                self.assertLessEqual(det.bbox.x_min, det.bbox.x_max)
                self.assertLessEqual(det.bbox.y_min, det.bbox.y_max)

    def test_real_model_classify_with_envelope(self):
        classifier = WasteClassifier(
            weights_path=PRETRAINED_MODEL_PATH,
            device="cpu",
            confidence_threshold=0.20,
        )
        img_path = FIXTURES_DIR / "mock_paper.png"
        envelope = classifier.classify_with_envelope(img_path)

        self.assertIsInstance(envelope, ResultEnvelope)
        self.assertTrue(envelope.request_id.startswith("req_waste_"))
        self.assertEqual(envelope.model_version, "yolov8n-waste-12cls-best")
        self.assertIsNotNone(envelope.generated_at)
        self.assertIsInstance(envelope.data, ClassificationResult)
