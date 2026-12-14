"""Overflow prediction (Step 5): XGBoost regression baseline for time-to-overflow.

Trained on a deterministic SYNTHETIC dataset; metrics are not representative of real bins.
See docs/overflow_prediction_spec.md. Importing this package does not import xgboost.
"""
from .dataset import (
    DatasetValidationError, ReadingRecord, SyntheticConfig, generate_synthetic_readings,
    load_csv, save_csv, validate_records,
)
from .features import (
    FEATURE_NAMES, WASTE_TYPES, FeatureConfig, FeatureRow, InsufficientHistoryError,
    InvalidReadingError, OverflowFeatureError, build_feature_row, feature_names,
)
from .model import MODEL_VERSION, OverflowModel, OverflowModelError, XGBoostParams
from .predictor import OverflowPredictor, RiskThresholds
from .training import (
    TrainingConfig, TrainingResult, build_examples, mae, r2, regression_metrics, rmse,
    run_training, split_bins, train_overflow_model,
)

__all__ = [
    "DatasetValidationError", "FEATURE_NAMES", "FeatureConfig", "FeatureRow",
    "InsufficientHistoryError", "InvalidReadingError", "MODEL_VERSION", "OverflowFeatureError",
    "OverflowModel", "OverflowModelError", "OverflowPredictor", "ReadingRecord",
    "RiskThresholds", "SyntheticConfig", "TrainingConfig", "TrainingResult", "WASTE_TYPES",
    "XGBoostParams", "build_examples", "build_feature_row", "feature_names",
    "generate_synthetic_readings", "load_csv", "mae", "r2", "regression_metrics", "rmse",
    "run_training", "save_csv", "split_bins", "train_overflow_model", "validate_records",
]
