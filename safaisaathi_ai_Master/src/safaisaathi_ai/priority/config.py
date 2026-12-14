"""Loads and validates configs/priority.yaml. All tunables come from there."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from safaisaathi_ai.contracts import WasteClass

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "priority.yaml"
ITEM_TYPES = ("bin", "request")
CURVES = (
    "fill_level_pct", "fill_rate_pct_per_hour", "waiting_hours_bin",
    "waiting_hours_request", "quantity_kg_bin",
)
FLOORS = ("bin_full", "request_past_sla", "bin_ewaste")


class PriorityConfigError(ValueError):
    """The priority configuration is missing something or is inconsistent."""


@dataclass(frozen=True)
class PriorityConfig:
    raw: Mapping[str, Any]

    # ---- construction -------------------------------------------------
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PriorityConfig":
        cfg = cls(raw=data)
        cfg._validate()
        return cfg

    @classmethod
    def from_file(cls, path: str | Path | None = None) -> "PriorityConfig":
        p = Path(path) if path else DEFAULT_CONFIG_PATH
        try:
            with open(p, encoding="utf-8") as fh:
                data = yaml.safe_load(fh)
        except FileNotFoundError as exc:
            raise PriorityConfigError(f"priority config not found: {p}") from exc
        if not isinstance(data, dict):
            raise PriorityConfigError(f"priority config must be a mapping: {p}")
        return cls.from_dict(data)

    # ---- accessors ----------------------------------------------------
    @property
    def version(self) -> str:
        return str(self.raw["version"])

    def weights(self, item_type: str) -> dict[str, float]:
        return {k: float(v) for k, v in self.raw["weights"][item_type].items()}

    def anchors(self, item_type: str) -> list[str]:
        return list(self.raw["anchors"][item_type])

    def curve(self, name: str) -> list[list[float]]:
        return [[float(x), float(y)] for x, y in self.raw["curves"][name]]

    def label(self, factor: str) -> str:
        return str(self.raw["labels"].get(factor, factor))

    def table(self, name: str) -> dict[str, float]:
        return {str(k).lower(): float(v) for k, v in self.raw[name].items()}

    @property
    def waste_class_vocabulary(self) -> dict[str, str]:
        return {str(k).lower(): str(v) for k, v in self.raw["waste_class_vocabulary"].items()}

    @property
    def closed_request_statuses(self) -> set[str]:
        return {str(s).lower() for s in self.raw["closed_request_statuses"]}

    @property
    def min_available_weight(self) -> float:
        return float(self.raw["coverage"]["min_available_weight"])

    def bin_setting(self, key: str) -> float:
        return float(self.raw["bin"][key])

    def floor(self, name: str) -> Mapping[str, Any]:
        return self.raw["safety_floors"][name]

    def level_thresholds(self) -> tuple[float, float, float]:
        lv = self.raw["levels"]
        return float(lv["critical"]), float(lv["high"]), float(lv["medium"])

    @property
    def max_factor_reasons(self) -> int:
        return int(self.raw["reasons"]["max_factor_reasons"])

    @property
    def min_reason_points(self) -> float:
        return float(self.raw["reasons"]["min_points"])

    @property
    def score_decimals(self) -> int:
        return int(self.raw["score_decimals"])

    # ---- validation ---------------------------------------------------
    def _validate(self) -> None:
        r = self.raw
        for key in ("version", "weights", "labels", "anchors", "coverage", "curves",
                    "severity_scores", "waste_type_scores", "location_scores",
                    "waste_class_vocabulary", "closed_request_statuses", "bin",
                    "safety_floors", "levels", "reasons", "score_decimals"):
            if key not in r:
                raise PriorityConfigError(f"missing config section: {key}")
        for t in ITEM_TYPES:
            w = r["weights"].get(t)
            if not w or any(float(v) <= 0 for v in w.values()):
                raise PriorityConfigError(f"weights.{t} must be non-empty and positive")
            if abs(sum(float(v) for v in w.values()) - 100.0) > 1e-9:
                raise PriorityConfigError(f"weights.{t} must sum to 100")
            anchors = r["anchors"].get(t)
            if not anchors or any(a not in w for a in anchors):
                raise PriorityConfigError(f"anchors.{t} must be factors of weights.{t}")
        for name in CURVES:
            pts = r["curves"].get(name)
            if not pts or len(pts) < 2:
                raise PriorityConfigError(f"curve {name} needs at least 2 points")
            xs = [float(p[0]) for p in pts]
            if xs != sorted(set(xs)):
                raise PriorityConfigError(f"curve {name} x values must be strictly increasing")
            if any(not 0.0 <= float(p[1]) <= 1.0 for p in pts):
                raise PriorityConfigError(f"curve {name} y values must be within 0..1")
        for name in ("severity_scores", "waste_type_scores", "location_scores"):
            if any(not 0.0 <= float(v) <= 1.0 for v in r[name].values()):
                raise PriorityConfigError(f"{name} values must be within 0..1")
        for name in FLOORS:
            if name not in r["safety_floors"]:
                raise PriorityConfigError(f"missing safety floor: {name}")
        c, h, m = self.level_thresholds()
        if not (c > h > m > 0):
            raise PriorityConfigError("levels must satisfy critical > high > medium > 0")
        if not 0 < self.min_available_weight <= 100:
            raise PriorityConfigError("coverage.min_available_weight must be in (0, 100]")
        valid_classes = {c.value for c in WasteClass}
        bad = set(r["waste_class_vocabulary"].values()) - valid_classes
        bad |= set(r["waste_type_scores"]) - valid_classes
        if bad:
            raise PriorityConfigError(f"unknown waste classes in config: {sorted(bad)}")


def load_priority_config(path: str | Path | None = None) -> PriorityConfig:
    return PriorityConfig.from_file(path)
