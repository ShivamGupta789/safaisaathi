"""FastAPI service for the SafaiSaathi intelligence layer.

Endpoints (spec section 7, "ML"):
    GET  /health
    POST /ml/priority              explainable priority scores for requests and bins
    POST /ml/route-optimize        OR-Tools capacitated multi-vehicle routing (CVRP)
    POST /ml/predict-overflow      XGBoost hours-to-overflow for one bin
    POST /ml/classify-waste        YOLO waste classification (multipart image upload)
    POST /ml/classify-waste/base64 same, for a base64 / data-URL image in JSON

Run from the safaisaathi_ai_Master folder:
    .venv/bin/uvicorn safaisaathi_ai.api.app:app --app-dir src --port 8000
"""
from __future__ import annotations

import base64
import binascii
import os
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from safaisaathi_ai.classification import ClassificationError, WasteClassifier
from safaisaathi_ai.contracts import (
    Bin, CollectionRecord, FillReading, OverflowPredictionResult, WasteClass, WasteRequest,
)
from safaisaathi_ai.contracts.outputs import ClassificationResult, RouteOptimizationResult
from safaisaathi_ai.prediction.overflow import (
    MODEL_VERSION as OVERFLOW_MODEL_VERSION, OverflowFeatureError, OverflowPredictor,
)
from safaisaathi_ai.priority import (
    BinPriorityInput, PriorityEngine, RequestPriorityInput, ScoredItem,
)
from safaisaathi_ai.routing import RoutingRequest, optimize_routes

PROJECT_ROOT = Path(__file__).resolve().parents[3]
YOLO_WEIGHTS = PROJECT_ROOT / "models_store" / "pretrained" / "yolov8n-waste-12cls-best.pt"
YOLO_CLASS_MAP = PROJECT_ROOT / "configs" / "class_maps" / "waste_yolo_map.yaml"
MAX_IMAGE_BYTES = 10 * 1024 * 1024

DEFAULT_CORS_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"


# --------------------------------------------------------------------------- models
class _ApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RequestItem(_ApiModel):
    request: WasteRequest
    zone_type: str | None = None          # e.g. hospital, market, school, residential
    waste_class: WasteClass | None = None  # overrides the class derived from request.category
    hazard_flag: bool = False


class BinItem(_ApiModel):
    bin: Bin
    fill_readings: list[FillReading] = Field(default_factory=list)
    collections: list[CollectionRecord] = Field(default_factory=list)
    overflow: OverflowPredictionResult | None = None
    waste_class: WasteClass | None = None
    hazard_flag: bool = False


class PriorityBody(_ApiModel):
    as_of: AwareDatetime | None = None     # defaults to now (UTC)
    requests: list[RequestItem] = Field(default_factory=list)
    bins: list[BinItem] = Field(default_factory=list)


class ScoredOut(_ApiModel):
    item_id: str
    item_type: str
    rank: int
    score: float
    priority_level: str
    reasons: list[str]
    contributions: dict[str, float]       # factor -> points on the 0-100 scale
    missing_factors: list[str]
    floor_applied: bool


class UnscoredOut(_ApiModel):
    item_id: str
    item_type: str
    reason: str
    missing_factors: list[str]


class PriorityOut(_ApiModel):
    ranked: list[ScoredOut]
    unscored: list[UnscoredOut]


class HistoryPoint(_ApiModel):
    timestamp: AwareDatetime
    fill_pct: float = Field(ge=0, le=100)


class OverflowBody(_ApiModel):
    bin_id: str = Field(min_length=1)
    timestamp: AwareDatetime
    fill_pct: float = Field(ge=0, le=100)
    history: list[HistoryPoint] = Field(default_factory=list)
    waste_type: str
    temperature_c: float | None = None


class ImageBody(_ApiModel):
    image: str = Field(min_length=1, description="base64 string or data: URL")


class Envelope(BaseModel):
    """Same shape as contracts.ResultEnvelope, with a free-form data payload."""
    model_config = ConfigDict(protected_namespaces=())
    request_id: str
    model_version: str | None = None
    generated_at: datetime
    data: Any
    warnings: list[str] = Field(default_factory=list)


def _envelope(prefix: str, data: Any, model_version: str | None = None,
              warnings: Sequence[str] = ()) -> Envelope:
    return Envelope(
        request_id=f"{prefix}-{uuid.uuid4().hex[:12]}",
        model_version=model_version,
        generated_at=datetime.now(timezone.utc),
        data=data,
        warnings=list(warnings),
    )


# --------------------------------------------------------------------------- engines
@lru_cache(maxsize=1)
def get_priority_engine() -> PriorityEngine:
    return PriorityEngine()


@lru_cache(maxsize=1)
def get_overflow_predictor() -> OverflowPredictor | None:
    try:
        return OverflowPredictor.load()
    except Exception:  # model files missing or unreadable -> endpoint reports 503
        return None


@lru_cache(maxsize=1)
def get_classifier() -> WasteClassifier:
    # backend=None: use YOLO when ultralytics + weights are present, otherwise the mock backend.
    return WasteClassifier(
        backend=None, weights_path=YOLO_WEIGHTS,
        config_path=YOLO_CLASS_MAP if YOLO_CLASS_MAP.exists() else None,
    )


def _classifier_is_mock(clf: WasteClassifier) -> bool:
    return type(clf.backend).__name__ == "MockClassificationBackend"


# --------------------------------------------------------------------------- app
def create_app() -> FastAPI:
    app = FastAPI(
        title="SafaiSaathi ML API",
        version="0.1.0",
        description="Priority, routing, overflow prediction and waste classification.",
    )
    origins = os.environ.get("ML_CORS_ORIGINS", DEFAULT_CORS_ORIGINS).split(",")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in origins if o.strip()],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        clf = get_classifier()
        predictor = get_overflow_predictor()
        return {
            "status": "healthy",
            "service": "SafaiSaathi ML API",
            "time": datetime.now(timezone.utc).isoformat(),
            "engines": {
                "priority": {"ready": True, "config_version": get_priority_engine().config.version},
                "routing": {"ready": True, "solver": "ortools"},
                "overflow": {"ready": predictor is not None,
                             "model_version": OVERFLOW_MODEL_VERSION if predictor else None},
                "classification": {"ready": clf.is_ready(), "backend": type(clf.backend).__name__,
                                   "model_name": clf.model_name,
                                   "mock": _classifier_is_mock(clf)},
            },
        }

    @app.post("/ml/priority", response_model=Envelope)
    def priority(body: PriorityBody) -> Envelope:
        if not body.requests and not body.bins:
            raise HTTPException(422, "send at least one item in 'requests' or 'bins'")
        engine = get_priority_engine()
        as_of = body.as_of or datetime.now(timezone.utc)
        inputs: list[BinPriorityInput | RequestPriorityInput] = [
            RequestPriorityInput(request=r.request, zone_type=r.zone_type,
                                 waste_class=r.waste_class, hazard_flag=r.hazard_flag)
            for r in body.requests
        ] + [
            BinPriorityInput(bin=b.bin, fill_readings=b.fill_readings, collections=b.collections,
                             overflow=b.overflow, waste_class=b.waste_class,
                             hazard_flag=b.hazard_flag)
            for b in body.bins
        ]
        try:
            results = engine.score_items(inputs, as_of)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

        scored = sorted((r for r in results if isinstance(r, ScoredItem)),
                        key=lambda s: (-s.score, s.item_id, s.item_type))
        unscored = [r for r in results if not isinstance(r, ScoredItem)]
        data = PriorityOut(
            ranked=[ScoredOut(item_id=s.item_id, item_type=s.item_type, rank=i, score=s.score,
                              priority_level=s.priority_level.value, reasons=list(s.reasons),
                              contributions=dict(s.contributions),
                              missing_factors=list(s.missing_factors),
                              floor_applied=s.floor_applied)
                    for i, s in enumerate(scored, start=1)],
            unscored=[UnscoredOut(item_id=u.item_id, item_type=u.item_type, reason=u.reason,
                                  missing_factors=list(u.missing_factors)) for u in unscored],
        )
        warnings = [f"{u.item_type} {u.item_id} not scored: {u.reason}" for u in unscored]
        return _envelope("priority", data, f"priority-config-{engine.config.version}", warnings)

    @app.post("/ml/route-optimize", response_model=Envelope)
    def route_optimize(body: RoutingRequest) -> Envelope:
        result: RouteOptimizationResult = optimize_routes(body)
        warnings = []
        if result.dropped_stop_ids:
            warnings.append(f"{len(result.dropped_stop_ids)} stop(s) could not be served "
                            "within vehicle capacity / route duration")
        return _envelope("route", result, "ortools-cvrp", warnings)

    @app.post("/ml/predict-overflow", response_model=Envelope)
    def predict_overflow(body: OverflowBody) -> Envelope:
        predictor = get_overflow_predictor()
        if predictor is None:
            raise HTTPException(503, "overflow model is not available "
                                     "(run scripts/train_overflow_model.py)")
        try:
            env = predictor.predict_envelope(
                bin_id=body.bin_id, timestamp=body.timestamp, fill_pct=body.fill_pct,
                history=[(h.timestamp, h.fill_pct) for h in body.history],
                waste_type=body.waste_type, temperature_c=body.temperature_c,
            )
        except OverflowFeatureError as e:
            raise HTTPException(422, str(e)) from e
        return _envelope("overflow", env.data, env.model_version, env.warnings)

    def _classify(raw: bytes) -> Envelope:
        if not raw:
            raise HTTPException(422, "image is empty")
        if len(raw) > MAX_IMAGE_BYTES:
            raise HTTPException(413, "image is larger than 10 MB")
        clf = get_classifier()
        try:
            env = clf.classify_with_envelope(raw)
        except ClassificationError as e:
            raise HTTPException(422, str(e)) from e
        result: ClassificationResult = env.data
        warnings = list(env.warnings)
        if _classifier_is_mock(clf):
            warnings.insert(0, "YOLO model unavailable: result comes from the MOCK classifier "
                               "and does not reflect the image")
        return _envelope("classify", result, env.model_version, warnings)

    @app.post("/ml/classify-waste", response_model=Envelope)
    async def classify_waste(file: UploadFile = File(...)) -> Envelope:
        return _classify(await file.read(MAX_IMAGE_BYTES + 1))

    @app.post("/ml/classify-waste/base64", response_model=Envelope)
    def classify_waste_base64(body: ImageBody) -> Envelope:
        data = body.image
        if data.startswith("data:"):
            _, _, data = data.partition(",")
        try:
            raw = base64.b64decode(data, validate=True)
        except (binascii.Error, ValueError) as e:
            raise HTTPException(422, "image is not valid base64") from e
        return _classify(raw)

    return app


app = create_app()
