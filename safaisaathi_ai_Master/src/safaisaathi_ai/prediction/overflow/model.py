"""XGBoost regression baseline: features -> hours until the bin overflows.

Storage layout (one directory per model, normally under models_store/trained/):
    model.json      XGBoost native booster (no pickle)
    metadata.json   schema version, feature names + config, hyper-parameters, horizon,
                    library version, training info and evaluation metrics

The metadata always says the model was trained on SYNTHETIC data. There is deliberately
no "accuracy" or "confidence" entry: this is a regression model.

xgboost is imported lazily, so the rest of the package imports without it.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .features import FeatureConfig, feature_names

SCHEMA_VERSION = 1
MODEL_VERSION = "overflow-xgb-synthetic-baseline-v1"
MODEL_FILE = "model.json"
METADATA_FILE = "metadata.json"


class OverflowModelError(RuntimeError):
    """The model cannot be trained, saved or loaded."""


@dataclass(frozen=True)
class XGBoostParams:
    n_estimators: int = 300
    max_depth: int = 4
    learning_rate: float = 0.05
    subsample: float = 0.9
    colsample_bytree: float = 0.9
    min_child_weight: float = 3.0
    reg_lambda: float = 1.0
    seed: int = 42


def _xgboost():
    try:
        import xgboost
    except ImportError as e:   # pragma: no cover - depends on the environment
        raise OverflowModelError(
            "xgboost is required for overflow prediction: pip install -r requirements.txt") from e
    return xgboost


def _json_safe(obj: Any) -> Any:
    """NaN / inf are not valid JSON: store them as null."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


class OverflowModel:
    def __init__(
        self,
        params: XGBoostParams | None = None,
        feature_config: FeatureConfig | None = None,
        horizon_hours: float = 72.0,
    ) -> None:
        if not math.isfinite(horizon_hours) or horizon_hours <= 0:
            raise ValueError("horizon_hours must be positive")
        self.params = params or XGBoostParams()
        self.feature_config = feature_config or FeatureConfig()
        self.horizon_hours = float(horizon_hours)
        self.feature_names = feature_names(self.feature_config)
        self.training_info: dict[str, Any] = {}
        self._regressor = None

    @property
    def is_fitted(self) -> bool:
        return self._regressor is not None

    # ------------------------------------------------------------------ train
    def fit(self, X_train, y_train, X_val=None, y_val=None) -> "OverflowModel":
        """Fit with fixed hyper-parameters. The validation set is only monitored/reported:
        it is not used for early stopping or tuning."""
        X, y = self._check_xy(X_train, y_train)
        xgb = _xgboost()
        p = self.params
        reg = xgb.XGBRegressor(
            objective="reg:squarederror", tree_method="hist", n_jobs=1,
            n_estimators=p.n_estimators, max_depth=p.max_depth, learning_rate=p.learning_rate,
            subsample=p.subsample, colsample_bytree=p.colsample_bytree,
            min_child_weight=p.min_child_weight, reg_lambda=p.reg_lambda, random_state=p.seed,
        )
        eval_set = None
        if X_val is not None and y_val is not None:
            eval_set = [self._check_xy(X_val, y_val)]
        reg.fit(X, y, eval_set=eval_set, verbose=False)
        self._regressor = reg
        return self

    # --------------------------------------------------------------- predict
    def predict(self, X) -> np.ndarray:
        """Hours to overflow, clipped to [0, horizon_hours]."""
        if self._regressor is None:
            raise OverflowModelError("model is not fitted or loaded")
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != len(self.feature_names):
            raise ValueError(
                f"X must have shape (n, {len(self.feature_names)}), got {arr.shape}")
        raw = np.asarray(self._regressor.predict(arr), dtype=np.float64)
        return np.clip(raw, 0.0, self.horizon_hours)

    # ------------------------------------------------------------ persistence
    def metadata(self) -> dict[str, Any]:
        return _json_safe({
            "schema_version": SCHEMA_VERSION,
            "model_version": MODEL_VERSION,
            "model_type": "xgboost.XGBRegressor",
            "xgboost_version": getattr(_xgboost(), "__version__", None),
            "target": "hours_to_overflow",
            "horizon_hours": self.horizon_hours,
            "feature_names": list(self.feature_names),
            "feature_config": self.feature_config.to_dict(),
            "params": asdict(self.params),
            "trained_on_synthetic_data": True,
            "disclaimer": ("Baseline trained on SYNTHETIC data. Metrics do not describe "
                           "real-world performance; retrain on real bin telemetry."),
            "training": self.training_info,
        })

    def save(self, directory: str | Path) -> Path:
        if self._regressor is None:
            raise OverflowModelError("cannot save a model that is not fitted")
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self._regressor.save_model(str(d / MODEL_FILE))
        (d / METADATA_FILE).write_text(
            json.dumps(self.metadata(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return d

    @classmethod
    def load(cls, directory: str | Path) -> "OverflowModel":
        d = Path(directory)
        meta_path, model_path = d / METADATA_FILE, d / MODEL_FILE
        if not meta_path.is_file() or not model_path.is_file():
            raise OverflowModelError(
                f"no saved overflow model in {d} (expected {MODEL_FILE} and {METADATA_FILE}); "
                "train one with scripts/train_overflow_model.py")
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta["schema_version"] != SCHEMA_VERSION:
                raise OverflowModelError(
                    f"unsupported model schema_version {meta['schema_version']!r}")
            fc = FeatureConfig.from_dict(meta["feature_config"])
            model = cls(XGBoostParams(**meta["params"]), fc, float(meta["horizon_hours"]))
            if list(model.feature_names) != list(meta["feature_names"]):
                raise OverflowModelError("saved feature names do not match the feature config")
            model.training_info = dict(meta.get("training") or {})
        except OverflowModelError:
            raise
        except (KeyError, TypeError, ValueError) as e:
            raise OverflowModelError(f"invalid model metadata in {meta_path}: {e}") from e
        reg = _xgboost().XGBRegressor()
        try:
            reg.load_model(str(model_path))
        except Exception as e:   # xgboost raises XGBoostError, whose type we avoid importing
            raise OverflowModelError(f"could not load {model_path}: {e}") from e
        model._regressor = reg
        return model

    # ------------------------------------------------------------------ utils
    def _check_xy(self, X, y) -> tuple[np.ndarray, np.ndarray]:
        Xa = np.asarray(X, dtype=np.float64)
        ya = np.asarray(y, dtype=np.float64)
        if Xa.ndim != 2 or Xa.shape[1] != len(self.feature_names):
            raise ValueError(f"X must have shape (n, {len(self.feature_names)}), got {Xa.shape}")
        if ya.shape != (Xa.shape[0],):
            raise ValueError(f"y must have shape ({Xa.shape[0]},), got {ya.shape}")
        if Xa.shape[0] == 0:
            raise ValueError("no training rows")
        if not np.all(np.isfinite(ya)):
            raise ValueError("y contains NaN or inf")
        if np.isinf(Xa).any():
            raise ValueError("X contains inf (NaN is allowed and means missing)")
        return Xa, ya
