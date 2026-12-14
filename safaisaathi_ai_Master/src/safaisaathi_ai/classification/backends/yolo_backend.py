"""YOLOv8 inference backend using the Ultralytics framework."""
from __future__ import annotations

from pathlib import Path
import time
from typing import Any

from PIL import Image

from safaisaathi_ai.classification.backends.base import BaseClassifierBackend
from safaisaathi_ai.classification.types import (
    InferenceError,
    ModelLoadError,
    RawDetection,
    RawInferenceResult,
)


class YOLOClassificationBackend(BaseClassifierBackend):
    """Ultralytics YOLO backend for waste classification and detection."""

    DEFAULT_WEIGHTS = Path("models_store/pretrained/yolov8n-waste-12cls-best.pt")

    def __init__(
        self,
        weights_path: str | Path | None = None,
        model_name: str | None = None,
        device: str | None = "cpu",
        lazy_load: bool = True,
    ) -> None:
        self.weights_path = Path(weights_path) if weights_path else self.DEFAULT_WEIGHTS
        self._model_name = model_name or self.weights_path.stem
        self.device = device
        self._model: Any = None

        if not lazy_load:
            self._ensure_loaded()

    @property
    def model_name(self) -> str:
        return self._model_name

    def is_available(self) -> bool:
        """Checks if Ultralytics is installed and the weights file exists."""
        try:
            import ultralytics  # noqa: F401
        except ImportError:
            return False
        return self.weights_path.exists() and self.weights_path.stat().st_size > 0

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ModelLoadError(
                "Ultralytics is not installed. Run 'pip install ultralytics' to use YOLO backend."
            ) from exc

        if not self.weights_path.exists():
            raise ModelLoadError(
                f"Model weights file not found: {self.weights_path}. "
                "Download the weights or specify a valid weights_path."
            )

        try:
            self._model = YOLO(str(self.weights_path))
        except Exception as exc:
            raise ModelLoadError(f"Failed to load YOLO model from {self.weights_path}: {exc}") from exc

    def predict(
        self,
        image: Image.Image,
        conf_threshold: float = 0.25,
    ) -> RawInferenceResult:
        self._ensure_loaded()

        start = time.perf_counter()
        try:
            # Run inference via Ultralytics YOLO
            results = self._model(
                image,
                conf=conf_threshold,
                verbose=False,
                device=self.device,
            )
        except Exception as exc:
            raise InferenceError(f"YOLO inference execution failed: {exc}") from exc

        detections: list[RawDetection] = []
        if results and len(results) > 0:
            res = results[0]
            boxes = getattr(res, "boxes", None)
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                clss = boxes.cls.cpu().numpy()
                names = res.names or {}

                for box, conf, cls_id in zip(xyxy, confs, clss):
                    label_str = names.get(int(cls_id), str(int(cls_id)))
                    bbox = (
                        float(box[0]),
                        float(box[1]),
                        float(box[2]),
                        float(box[3]),
                    )
                    detections.append(
                        RawDetection(
                            raw_label=label_str,
                            confidence=float(conf),
                            bbox=bbox,
                        )
                    )

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return RawInferenceResult(
            detections=detections,
            model_name=self._model_name,
            inference_time_ms=round(elapsed_ms, 2),
        )
