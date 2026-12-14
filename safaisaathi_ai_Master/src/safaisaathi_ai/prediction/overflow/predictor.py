"""Predict time-to-overflow for one bin and return the shared output contract.

    predictor = OverflowPredictor.load()                      # models_store/trained/overflow_xgb
    result = predictor.predict(bin_id="b1", timestamp=now, fill_pct=62.0,
                               history=fill_readings, waste_type="organic")

`result` is a `contracts.OverflowPredictionResult`:
  * `hours_to_full`        the model's predicted hours until the bin reaches 100 %, within
                           [0, horizon_hours]; `horizon_hours` itself means "at least that long";
  * `horizon_hours`        the longest horizon the model was trained to predict;
  * `risk_level`           a fixed RULE on hours_to_full (see `RiskThresholds`), not a learned
                           or probabilistic output;
  * `overflow_probability` None. A regression model has no calibrated probability and none
                           is invented. The Priority Engine already treats None as "factor
                           missing" and renormalises its weights.

Problems with the input raise a subclass of `OverflowFeatureError` (a ValueError):
`InvalidReadingError` or `InsufficientHistoryError`. `try_predict` turns those into a
(None, reason) pair for callers that prefer not to catch. History is never invented.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from ...contracts import FillReading, Level, OverflowPredictionResult, ResultEnvelope
from .features import (
    InsufficientHistoryError, InvalidReadingError, OverflowFeatureError, build_feature_row,
)
from .model import MODEL_VERSION, OverflowModel
from .training import default_output_dir

SYNTHETIC_MODEL_WARNING = (
    "Overflow model is a baseline trained on synthetic data; its estimates are not validated "
    "against real bins."
)


@dataclass(frozen=True)
class RiskThresholds:
    """Operational rule: predicted hours-to-full below `high_below_hours` is HIGH risk, below
    `medium_below_hours` is MEDIUM, otherwise LOW. Tune with operations, not with the model."""

    high_below_hours: float = 6.0
    medium_below_hours: float = 24.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.high_below_hours) and math.isfinite(self.medium_below_hours)
                and 0 < self.high_below_hours < self.medium_below_hours):
            raise ValueError("need 0 < high_below_hours < medium_below_hours")

    def level(self, hours_to_full: float) -> Level:
        if hours_to_full < self.high_below_hours:
            return Level.HIGH
        if hours_to_full < self.medium_below_hours:
            return Level.MEDIUM
        return Level.LOW


class OverflowPredictor:
    def __init__(self, model: OverflowModel, thresholds: RiskThresholds | None = None) -> None:
        if not model.is_fitted:
            raise ValueError("OverflowPredictor needs a fitted or loaded model")
        self.model = model
        self.thresholds = thresholds or RiskThresholds()

    @classmethod
    def load(cls, model_dir: str | Path | None = None,
             thresholds: RiskThresholds | None = None) -> "OverflowPredictor":
        return cls(OverflowModel.load(model_dir or default_output_dir()), thresholds)

    # ------------------------------------------------------------------ API
    def predict(
        self, *, bin_id: str, timestamp: datetime, fill_pct: float,
        history: Sequence[FillReading | tuple[datetime, float]] | None,
        waste_type: Any, temperature_c: float | None = None,
    ) -> OverflowPredictionResult:
        return self._predict(bin_id, timestamp, fill_pct, history, waste_type, temperature_c)[0]

    def predict_envelope(
        self, *, bin_id: str, timestamp: datetime, fill_pct: float,
        history: Sequence[FillReading | tuple[datetime, float]] | None,
        waste_type: Any, temperature_c: float | None = None,
        request_id: str | None = None, generated_at: datetime | None = None,
    ) -> ResultEnvelope[OverflowPredictionResult]:
        """Same prediction wrapped in the shared envelope (model version + warnings)."""
        result, warnings = self._predict(
            bin_id, timestamp, fill_pct, history, waste_type, temperature_c)
        return ResultEnvelope[OverflowPredictionResult](
            request_id=request_id or f"overflow-{result.bin_id}-{timestamp.isoformat()}",
            model_version=MODEL_VERSION,
            generated_at=generated_at or datetime.now(timezone.utc),
            data=result,
            warnings=warnings,
        )

    def try_predict(self, **kwargs: Any) -> tuple[OverflowPredictionResult | None, str | None]:
        """(result, None) on success, (None, reason) when the input cannot be predicted from."""
        try:
            return self.predict(**kwargs), None
        except OverflowFeatureError as e:
            return None, str(e)

    # -------------------------------------------------------------- internal
    def _predict(self, bin_id, timestamp, fill_pct, history, waste_type, temperature_c):
        if not isinstance(bin_id, str) or not bin_id.strip():
            raise InvalidReadingError("bin_id must be a non-empty string")
        bin_id = bin_id.strip()

        pairs = []
        for i, h in enumerate(history or ()):
            if isinstance(h, FillReading):
                if h.bin_id != bin_id:
                    raise InvalidReadingError(
                        f"history[{i}] belongs to bin {h.bin_id!r}, not {bin_id!r}")
                pairs.append((h.timestamp, h.fill_pct))
            else:
                pairs.append(h)

        row = build_feature_row(
            timestamp, fill_pct, pairs, waste_type, temperature_c, self.model.feature_config)
        hours = float(self.model.predict(row.values.reshape(1, -1))[0])

        warnings = [SYNTHETIC_MODEL_WARNING]
        if row.n_ignored_not_prior:
            warnings.append(f"ignored {row.n_ignored_not_prior} history reading(s) not earlier "
                            "than the prediction time")
        if row.n_ignored_stale:
            warnings.append(f"ignored {row.n_ignored_stale} history reading(s) older than "
                            f"{self.model.feature_config.lookback_hours:g} h")
        if row.collection_detected:
            warnings.append("bin was emptied within the history window; only readings since "
                            "then were used")
        if math.isnan(row.values[self.model.feature_names.index("temperature_c")]):
            warnings.append("temperature not available (treated as missing)")

        result = OverflowPredictionResult(
            bin_id=bin_id,
            overflow_probability=None,
            horizon_hours=self.model.horizon_hours,
            risk_level=self.thresholds.level(hours),
            hours_to_full=hours,
        )
        return result, warnings


__all__ = [
    "InsufficientHistoryError", "InvalidReadingError", "OverflowPredictor", "RiskThresholds",
    "SYNTHETIC_MODEL_WARNING",
]
