"""Class mapping and label aggregation layer for waste classification."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from safaisaathi_ai.contracts.common import WasteClass
from safaisaathi_ai.contracts.outputs import BoundingBox, ClassificationResult, Detection
from safaisaathi_ai.classification.types import RawDetection


DEFAULT_CLASS_MAP: dict[str, str] = {
    # E-waste & hazardous
    "battery": "e-waste",
    "e-waste": "e-waste",
    "electronic waste": "e-waste",
    "electronics": "e-waste",

    # Organic
    "biological": "organic",
    "organic": "organic",
    "organic waste": "organic",
    "food": "organic",
    "food waste": "organic",
    "vegetation": "organic",

    # Glass
    "brown-glass": "glass",
    "green-glass": "glass",
    "white-glass": "glass",
    "glass": "glass",
    "glass bottle": "glass",

    # Paper & Cardboard
    "cardboard": "paper",
    "paper": "paper",
    "cardboard box": "paper",
    "newspaper": "paper",

    # Metal
    "metal": "metal",
    "can": "metal",
    "aluminum can": "metal",

    # Plastic
    "plastic": "plastic",
    "plastic bottle": "plastic",
    "plastic bag": "plastic",

    # Mixed & other
    "clothes": "mixed",
    "shoes": "mixed",
    "trash": "mixed",
    "garbage": "mixed",
    "medical waste": "mixed",
    "mixed": "mixed",
}

DEFAULT_HAZARD_CLASSES: set[str] = {
    "battery",
    "e-waste",
    "electronic waste",
    "electronics",
    "medical waste",
}


class ClassMapper:
    """Maps raw detector labels to canonical SafaiSaathi WasteClasses and aggregates results."""

    def __init__(
        self,
        config_path: str | Path | None = None,
        custom_map: Mapping[str, str] | None = None,
        hazard_classes: Sequence[str] | None = None,
        version: str = "yolo_waste_v1",
        default_class: WasteClass = WasteClass.MIXED,
    ) -> None:
        self.version = version
        self.default_class = default_class
        self._map: dict[str, WasteClass] = {}
        self._hazard_classes: set[str] = set(DEFAULT_HAZARD_CLASSES)

        # 1. Start with defaults
        for k, v in DEFAULT_CLASS_MAP.items():
            self._map[k.lower().strip()] = WasteClass(v)

        # 2. Overlay YAML config if provided
        if config_path is not None:
            self._load_yaml(Path(config_path))

        # 3. Overlay custom programmatic overrides
        if custom_map:
            for k, v in custom_map.items():
                self._map[k.lower().strip()] = WasteClass(v)

        if hazard_classes is not None:
            self._hazard_classes = {c.lower().strip() for c in hazard_classes}

    def _load_yaml(self, path: Path) -> None:
        if not path.exists():
            return
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

        if "version" in cfg:
            self.version = str(cfg["version"])

        if "default_class" in cfg:
            self.default_class = WasteClass(cfg["default_class"])

        if "hazard_classes" in cfg:
            self._hazard_classes = {str(c).lower().strip() for c in cfg["hazard_classes"]}

        if "class_map" in cfg and isinstance(cfg["class_map"], dict):
            for k, v in cfg["class_map"].items():
                self._map[str(k).lower().strip()] = WasteClass(str(v))

    def is_hazard(self, raw_label: str) -> bool:
        """Determines if a raw label represents hazardous waste (e.g. battery, e-waste, medical)."""
        normalized = raw_label.lower().strip()
        if normalized in self._hazard_classes:
            return True
        mapped = self._map.get(normalized)
        if mapped == WasteClass.E_WASTE:
            return True
        return False

    def map_raw_label(self, raw_label: str) -> WasteClass:
        """Maps a raw label string to canonical WasteClass."""
        normalized = raw_label.lower().strip()
        return self._map.get(normalized, self.default_class)

    def to_detection(self, raw: RawDetection) -> Detection:
        """Transforms a RawDetection into the formal Pydantic Detection contract."""
        mapped = self.map_raw_label(raw.raw_label)
        confidence = max(0.0, min(1.0, float(raw.confidence)))

        bbox: BoundingBox | None = None
        if raw.bbox is not None:
            x_min, y_min, x_max, y_max = raw.bbox
            # Ensure coordinates form an ordered box
            x1 = min(x_min, x_max)
            x2 = max(x_min, x_max)
            y1 = min(y_min, y_max)
            y2 = max(y_min, y_max)
            bbox = BoundingBox(
                x_min=round(float(x1), 2),
                y_min=round(float(y1), 2),
                x_max=round(float(x2), 2),
                y_max=round(float(y2), 2),
            )

        return Detection(
            raw_label=raw.raw_label,
            mapped_label=mapped,
            confidence=round(confidence, 4),
            bbox=bbox,
        )

    def aggregate_classification(
        self,
        raw_detections: Sequence[RawDetection],
        model_name: str,
        mixed_diversity_threshold: float = 0.35,
    ) -> ClassificationResult:
        """Aggregates raw detections into the final ClassificationResult contract."""
        if not raw_detections:
            return ClassificationResult(
                label=self.default_class,
                confidence=0.0,
                model_name=model_name,
                mapping_version=self.version,
                raw_label=None,
                hazard_flag=False,
                used_fallback=True,
                detections=[],
            )

        detections = [self.to_detection(r) for r in raw_detections]

        # Check hazard flag across all detections
        hazard_flag = any(self.is_hazard(d.raw_label) for d in detections)

        # Separate detections by mapped class
        class_detections: dict[WasteClass, list[Detection]] = {}
        for d in detections:
            class_detections.setdefault(d.mapped_label, []).append(d)

        # If multiple distinct classes are present with significant confidence, it's mixed waste
        distinct_strong_classes = [
            cls for cls, dets in class_detections.items()
            if any(det.confidence >= mixed_diversity_threshold for det in dets)
        ]

        # Sort all detections by confidence descending
        sorted_detections = sorted(detections, key=lambda d: d.confidence, reverse=True)
        top_detection = sorted_detections[0]

        # If 2 or more distinct classes are strongly detected, categorize whole image as MIXED
        if len(distinct_strong_classes) >= 2 and top_detection.confidence < 0.90:
            final_label = WasteClass.MIXED
            final_raw = None
            final_confidence = round(top_detection.confidence, 4)
        else:
            final_label = top_detection.mapped_label
            final_raw = top_detection.raw_label
            final_confidence = round(top_detection.confidence, 4)

        return ClassificationResult(
            label=final_label,
            confidence=final_confidence,
            model_name=model_name,
            mapping_version=self.version,
            raw_label=final_raw,
            hazard_flag=hazard_flag,
            used_fallback=False,
            detections=detections,
        )
