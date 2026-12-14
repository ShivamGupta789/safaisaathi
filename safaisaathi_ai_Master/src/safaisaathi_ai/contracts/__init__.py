"""Pydantic contracts for the SafaiSaathi AI service.

Dependency order (no cycles): common <- entities, history, outputs.
"""
from .common import (
    DataEnvelope, Id, LatLng, Level, PriorityLevel, ResultEnvelope, WasteClass,
)
from .entities import Bin, Facility, Vehicle, WasteRequest
from .history import CollectionRecord, DumpingEvent, FillReading, SlaRecord
from .outputs import (
    AnomalyResult, BoundingBox, ClassificationResult, Detection, DynamicRerouteResult,
    ForecastPoint, OverflowPredictionResult, PriorityResult, RecommendationResult,
    Route, RouteOptimizationResult, RouteStop, SkippedStopInfo, SlaRiskResult,
    WasteForecastResult,
)

__all__ = [
    "DataEnvelope", "Id", "LatLng", "Level", "PriorityLevel", "ResultEnvelope", "WasteClass",
    "Bin", "Facility", "Vehicle", "WasteRequest",
    "CollectionRecord", "DumpingEvent", "FillReading", "SlaRecord",
    "AnomalyResult", "BoundingBox", "ClassificationResult", "Detection", "DynamicRerouteResult",
    "ForecastPoint", "OverflowPredictionResult", "PriorityResult", "RecommendationResult", "Route",
    "RouteOptimizationResult", "RouteStop", "SkippedStopInfo", "SlaRiskResult", "WasteForecastResult",
]
