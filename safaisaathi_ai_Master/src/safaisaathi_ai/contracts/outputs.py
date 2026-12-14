"""Results produced by Person 4's features (shapes only; no logic).

Wrap any of these in `ResultEnvelope[...]` (see common.py) when returning them.
"""
from typing import Literal

from pydantic import AwareDatetime, ConfigDict, Field, model_validator

from .common import (
    Id, Level, LatLng, NonNegative, OutputModel, Percent, PriorityLevel, Probability, Positive,
    WasteClass,
)


# ---- 9. Waste classification -------------------------------------------
class BoundingBox(OutputModel):
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    @model_validator(mode="after")
    def _ordered(self):
        if self.x_max < self.x_min or self.y_max < self.y_min:
            raise ValueError("bbox max must not be smaller than min")
        return self


class Detection(OutputModel):
    raw_label: str = Field(min_length=1)  # exactly what the pretrained model said
    mapped_label: WasteClass  # after the class-mapping layer
    confidence: Probability
    bbox: BoundingBox | None = None


class ClassificationResult(OutputModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    label: WasteClass  # final mapped label for the image
    confidence: Probability
    model_name: str
    mapping_version: str
    raw_label: str | None = None  # None when label was derived (e.g. "mixed")
    hazard_flag: bool = False
    used_fallback: bool = False
    detections: list[Detection] = Field(default_factory=list)


# ---- 10. Overflow prediction -------------------------------------------
class OverflowPredictionResult(OutputModel):
    bin_id: Id
    # None when the predictor is a regression model (e.g. the XGBoost time-to-overflow
    # baseline): it has no calibrated probability and none is invented. The Priority
    # Engine treats None as "overflow_risk missing".
    overflow_probability: Probability | None = None
    horizon_hours: Positive
    risk_level: Level
    hours_to_full: NonNegative | None = None


# ---- 11. Waste forecast ------------------------------------------------
class ForecastPoint(OutputModel):
    timestamp: AwareDatetime
    predicted_kg: NonNegative
    lower_kg: NonNegative | None = None
    upper_kg: NonNegative | None = None

    @model_validator(mode="after")
    def _interval_order(self):
        if self.lower_kg is not None and self.upper_kg is not None and self.lower_kg > self.upper_kg:
            raise ValueError("lower_kg must not exceed upper_kg")
        return self


class WasteForecastResult(OutputModel):
    ward_id: Id
    points: list[ForecastPoint] = Field(min_length=1)
    granularity: Literal["hourly", "daily"] = "daily"


# ---- 12. SLA risk --------------------------------------------------------
class SlaRiskResult(OutputModel):
    request_id: Id
    breach_probability: Probability
    risk_level: Level
    hours_remaining: float | None = None  # negative = already past SLA
    top_factors: list[str] = Field(default_factory=list)


# ---- 13. Priority --------------------------------------------------------
class PriorityResult(OutputModel):
    item_id: Id
    item_type: Literal["bin", "request"]
    score: Percent
    rank: int = Field(ge=1)
    reasons: list[str] = Field(default_factory=list)
    priority_level: PriorityLevel | None = None


# ---- 14. Route optimization ----------------------------------------------
class RouteStop(OutputModel):
    stop_id: Id
    eta: AwareDatetime | None = None
    load_after_kg: NonNegative | None = None
    location: LatLng | None = None


class Route(OutputModel):
    vehicle_id: Id
    stops: list[RouteStop]
    distance_km: NonNegative
    duration_min: NonNegative


class RouteOptimizationResult(OutputModel):
    routes: list[Route]
    dropped_stop_ids: list[Id] = Field(default_factory=list)
    total_distance_km: NonNegative = 0.0


class SkippedStopInfo(OutputModel):
    stop_id: Id
    reason: str
    demand_kg: NonNegative = 0.0
    priority_score: float | None = None


class DynamicRerouteResult(OutputModel):
    reroute_id: Id
    triggered: bool
    trigger_type: str
    trigger_reason: str
    vehicle_id: Id
    previous_route: Route
    updated_route: Route | None = None
    completed_stops: list[RouteStop] = Field(default_factory=list)
    remaining_stops: list[RouteStop] = Field(default_factory=list)
    added_stops: list[RouteStop] = Field(default_factory=list)
    skipped_stops: list[SkippedStopInfo] = Field(default_factory=list)
    total_distance: NonNegative = 0.0
    estimated_duration: NonNegative = 0.0
    capacity_used: NonNegative = 0.0
    capacity_remaining: NonNegative = 0.0
    rerouted_at: AwareDatetime
    warnings: list[str] = Field(default_factory=list)


# ---- 15. Anomaly -----------------------------------------------------------
class AnomalyResult(OutputModel):
    entity_id: Id
    entity_type: str  # e.g. "bin", "location"
    is_anomaly: bool
    score: float
    detected_at: AwareDatetime
    anomaly_type: str | None = None
    reasons: list[str] = Field(default_factory=list)


# ---- 16. Recommendation ----------------------------------------------------
class RecommendationResult(OutputModel):
    recommendation_id: Id
    action_type: str
    title: str = Field(min_length=1)
    priority: Level
    description: str | None = None
    target_ids: list[Id] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)  # refs to the model/rule outputs used
