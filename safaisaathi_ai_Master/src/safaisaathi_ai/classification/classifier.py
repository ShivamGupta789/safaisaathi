"""Unified high-level service interface for waste image classification."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import uuid

from safaisaathi_ai.contracts.common import ResultEnvelope, WasteClass
from safaisaathi_ai.contracts.outputs import ClassificationResult
from safaisaathi_ai.classification.backends.base import BaseClassifierBackend
from safaisaathi_ai.classification.backends.mock_backend import MockClassificationBackend
from safaisaathi_ai.classification.backends.yolo_backend import YOLOClassificationBackend
from safaisaathi_ai.classification.mapping import ClassMapper
from safaisaathi_ai.classification.preprocess import load_and_preprocess_image
from safaisaathi_ai.classification.types import (
    ClassificationError,
    ImageSource,
)


class WasteClassifier:
    """High-level service interface for classifying waste images.

    Complies with SafaiSaathi contracts and supports both real YOLOv8 models
    and deterministic mock backends.
    """

    DEFAULT_MAP_CONFIG = Path("configs/class_maps/waste_yolo_map.yaml")

    def __init__(
        self,
        backend: BaseClassifierBackend | str | None = None,
        weights_path: str | Path | None = None,
        config_path: str | Path | None = None,
        confidence_threshold: float = 0.25,
        target_size: tuple[int, int] | None = None,
        device: str | None = "cpu",
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.target_size = target_size

        # Resolve mapper configuration
        map_path = Path(config_path) if config_path else self.DEFAULT_MAP_CONFIG
        self.mapper = ClassMapper(config_path=map_path if map_path.exists() else None)

        # Resolve backend
        if isinstance(backend, BaseClassifierBackend):
            self.backend = backend
        elif backend == "mock":
            self.backend = MockClassificationBackend()
        elif backend == "yolo" or backend is None:
            # Try initializing YOLO backend
            yolo_backend = YOLOClassificationBackend(
                weights_path=weights_path,
                device=device,
                lazy_load=True,
            )
            if yolo_backend.is_available() or backend == "yolo":
                self.backend = yolo_backend
            else:
                # Fallback to mock backend if weights or dependencies are absent
                self.backend = MockClassificationBackend()
        else:
            raise ValueError(f"Unknown backend specification: {backend}")

    @property
    def model_name(self) -> str:
        return self.backend.model_name

    def is_ready(self) -> bool:
        """Returns True if the backend is ready for inference."""
        return self.backend.is_available()

    @staticmethod
    def get_supported_classes() -> list[str]:
        """Returns all 7 canonical SafaiSaathi waste classes."""
        return [wc.value for wc in WasteClass]

    def get_model_info(self) -> dict[str, Any]:
        """Returns metadata about the active classifier setup."""
        return {
            "backend": type(self.backend).__name__,
            "model_name": self.backend.model_name,
            "mapping_version": self.mapper.version,
            "confidence_threshold": self.confidence_threshold,
            "supported_classes": self.get_supported_classes(),
            "is_ready": self.is_ready(),
        }

    def classify(self, image: ImageSource) -> ClassificationResult:
        """Executes single-image inference and returns a validated ClassificationResult.

        Args:
            image: Image file path, Path object, raw bytes, PIL Image, or numpy array.

        Returns:
            ClassificationResult contract containing predicted waste class, confidence,
            hazard_flag, raw_label, and detections with bounding boxes.

        Raises:
            ImageLoadError: if image path cannot be found.
            InvalidImageError: if image data is corrupted, empty, or unparseable.
            InferenceError: if inference execution fails.
        """
        # 1. Preprocess and validate image
        pil_image = load_and_preprocess_image(image, target_size=self.target_size)

        # 2. Run raw backend inference
        raw_result = self.backend.predict(
            pil_image,
            conf_threshold=self.confidence_threshold,
        )

        # 3. Canonical class mapping and aggregation
        result = self.mapper.aggregate_classification(
            raw_detections=raw_result.detections,
            model_name=raw_result.model_name,
        )

        return result

    def classify_with_envelope(
        self,
        image: ImageSource,
        request_id: str | None = None,
    ) -> ResultEnvelope[ClassificationResult]:
        """Runs classification and wraps output in the standard ResultEnvelope contract."""
        req_id = request_id or f"req_waste_{uuid.uuid4().hex[:12]}"
        result = self.classify(image)

        warnings: list[str] = []
        if result.used_fallback:
            warnings.append("No waste objects detected with sufficient confidence; fallback class assigned.")
        if result.hazard_flag:
            warnings.append("Hazardous waste detected (e-waste/chemical/medical risk). Handle with caution.")

        return ResultEnvelope[ClassificationResult](
            request_id=req_id,
            model_version=self.backend.model_name,
            generated_at=datetime.now(timezone.utc),
            data=result,
            warnings=warnings,
        )
