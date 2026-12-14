"""Mock inference backend for deterministic, dependency-free testing."""
from __future__ import annotations

import time
from typing import Sequence

from PIL import Image

from safaisaathi_ai.classification.backends.base import BaseClassifierBackend
from safaisaathi_ai.classification.types import (
    InferenceError,
    RawDetection,
    RawInferenceResult,
)


class MockClassificationBackend(BaseClassifierBackend):
    """In-memory mock backend for unit testing and offline execution.

    Allows mocking specific detections, bounding boxes, or failure modes
    without needing PyTorch, Ultralytics, or downloaded weight files.
    """

    def __init__(
        self,
        model_name: str = "mock-yolo-v1",
        fixed_detections: Sequence[RawDetection] | None = None,
        simulate_failure: bool = False,
        default_label: str = "plastic",
        default_confidence: float = 0.88,
        default_bbox: tuple[float, float, float, float] | None = (20.0, 30.0, 200.0, 250.0),
    ) -> None:
        self._model_name = model_name
        self.fixed_detections = list(fixed_detections) if fixed_detections is not None else None
        self.simulate_failure = simulate_failure
        self.default_label = default_label
        self.default_confidence = default_confidence
        self.default_bbox = default_bbox
        self.call_count = 0

    @property
    def model_name(self) -> str:
        return self._model_name

    def is_available(self) -> bool:
        return True

    def set_fixed_detections(self, detections: Sequence[RawDetection] | None) -> None:
        """Dynamically set or clear fixed detections for upcoming predictions."""
        self.fixed_detections = list(detections) if detections is not None else None

    def predict(
        self,
        image: Image.Image,
        conf_threshold: float = 0.25,
    ) -> RawInferenceResult:
        self.call_count += 1

        if self.simulate_failure:
            raise InferenceError("Simulated backend inference failure")

        start = time.perf_counter()

        if self.fixed_detections is not None:
            # Filter detections by confidence threshold
            filtered = [
                d for d in self.fixed_detections
                if d.confidence >= conf_threshold
            ]
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return RawInferenceResult(
                detections=filtered,
                model_name=self._model_name,
                inference_time_ms=round(elapsed_ms, 2),
            )

        # Default detection if no fixed detections provided
        w, h = image.size
        # Scaled bbox
        bbox = (
            min(self.default_bbox[0], w - 1),
            min(self.default_bbox[1], h - 1),
            min(self.default_bbox[2], w),
            min(self.default_bbox[3], h),
        ) if self.default_bbox else None

        detections: list[RawDetection] = []
        if self.default_confidence >= conf_threshold:
            detections.append(
                RawDetection(
                    raw_label=self.default_label,
                    confidence=self.default_confidence,
                    bbox=bbox,
                )
            )

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return RawInferenceResult(
            detections=detections,
            model_name=self._model_name,
            inference_time_ms=round(elapsed_ms, 2),
        )
