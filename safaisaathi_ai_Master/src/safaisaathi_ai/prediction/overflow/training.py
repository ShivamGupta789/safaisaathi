"""Reproducible training pipeline for the overflow baseline (synthetic data).

    python -m safaisaathi_ai.prediction.overflow.training      (with PYTHONPATH=src)
    python scripts/train_overflow_model.py

Pipeline: generate/load dataset -> validate -> feature engineering -> train/validation/test
split -> train XGBoost -> evaluate (MAE, RMSE, R2) -> save.

Leakage control
  * Features use only readings strictly before each row's timestamp (features.py).
  * The split is by BIN, not by row: all rows of a bin go to exactly one of train /
    validation / test. Neighbouring hourly rows of one fill cycle are almost identical, so
    a random row split would leak the test set into training.
  * The validation set is only reported; hyper-parameters are fixed in advance.

!! Metrics are computed on SYNTHETIC data. They are NOT representative of real-world
!! deployment; do not quote them as the accuracy of the system.
"""
from __future__ import annotations

import argparse
import json
import math
from bisect import bisect_left
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Sequence

import numpy as np

from .dataset import (
    ReadingRecord, SyntheticConfig, generate_synthetic_readings, load_csv, save_csv,
    validate_records,
)
from .features import (
    FeatureConfig, InsufficientHistoryError, build_feature_row, feature_names,
)
from .model import OverflowModel, XGBoostParams, _json_safe

DEFAULT_SEED = 42


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = DEFAULT_SEED
    train_frac: float = 0.70
    val_frac: float = 0.15            # the remainder is the test set
    synthetic: SyntheticConfig = field(default_factory=SyntheticConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    params: XGBoostParams = field(default_factory=XGBoostParams)

    def __post_init__(self) -> None:
        if not (0 < self.train_frac < 1 and 0 < self.val_frac < 1
                and self.train_frac + self.val_frac < 1):
            raise ValueError("train_frac and val_frac must be in (0, 1) and sum to less than 1")


# ---------------------------------------------------------------- examples
@dataclass(frozen=True)
class TrainingExamples:
    X: np.ndarray                     # (n, n_features), NaN = missing
    y: np.ndarray                     # (n,) hours_to_overflow
    bin_ids: list[str]
    timestamps: list
    feature_names: tuple[str, ...]
    n_skipped_insufficient_history: int


def build_examples(
    records: Sequence[ReadingRecord], config: FeatureConfig | None = None,
) -> TrainingExamples:
    """One example per record that has enough history. For record k of a bin the history is
    ONLY that bin's readings strictly before record k (never k itself or later)."""
    cfg = config or FeatureConfig()
    by_bin: dict[str, list[ReadingRecord]] = {}
    for r in records:
        by_bin.setdefault(r.bin_id, []).append(r)

    rows, ys, ids, stamps = [], [], [], []
    skipped = 0
    lookback = timedelta(hours=cfg.lookback_hours)
    for bin_id in sorted(by_bin):
        series = sorted(by_bin[bin_id], key=lambda r: r.timestamp)
        times = [r.timestamp for r in series]
        for k, r in enumerate(series):
            lo = bisect_left(times, r.timestamp - lookback)
            history = [(s.timestamp, s.fill_pct) for s in series[lo:k]]
            try:
                row = build_feature_row(
                    r.timestamp, r.fill_pct, history, r.waste_type, r.temperature_c, cfg)
            except InsufficientHistoryError:
                skipped += 1
                continue
            rows.append(row.values)
            ys.append(r.hours_to_overflow)
            ids.append(bin_id)
            stamps.append(r.timestamp)
    n_feat = len(feature_names(cfg))
    X = np.vstack(rows) if rows else np.empty((0, n_feat))
    return TrainingExamples(X, np.asarray(ys, dtype=np.float64), ids, stamps,
                            feature_names(cfg), skipped)


# ------------------------------------------------------------------- split
def split_bins(
    bin_ids: Sequence[str], seed: int = DEFAULT_SEED,
    train_frac: float = 0.70, val_frac: float = 0.15,
) -> dict[str, list[str]]:
    """Deterministic bin-level split. Every split gets at least one bin."""
    unique = sorted(set(bin_ids))
    if len(unique) < 3:
        raise ValueError("need at least 3 distinct bins for a train/validation/test split")
    order = np.random.default_rng(seed).permutation(len(unique))
    shuffled = [unique[i] for i in order]
    n = len(shuffled)
    n_train = min(max(1, round(n * train_frac)), n - 2)
    n_val = min(max(1, round(n * val_frac)), n - n_train - 1)
    return {
        "train": sorted(shuffled[:n_train]),
        "validation": sorted(shuffled[n_train:n_train + n_val]),
        "test": sorted(shuffled[n_train + n_val:]),
    }


# ----------------------------------------------------------------- metrics
def mae(y_true, y_pred) -> float:
    a, b = _pair(y_true, y_pred)
    return float(np.mean(np.abs(a - b)))


def rmse(y_true, y_pred) -> float:
    a, b = _pair(y_true, y_pred)
    return float(math.sqrt(np.mean((a - b) ** 2)))


def r2(y_true, y_pred) -> float:
    """Coefficient of determination; NaN when y_true is constant (R2 is undefined then)."""
    a, b = _pair(y_true, y_pred)
    ss_tot = float(np.sum((a - a.mean()) ** 2))
    if ss_tot == 0.0:
        return math.nan
    return 1.0 - float(np.sum((a - b) ** 2)) / ss_tot


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    return {"mae_hours": mae(y_true, y_pred), "rmse_hours": rmse(y_true, y_pred),
            "r2": r2(y_true, y_pred)}


def _pair(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(y_true, dtype=np.float64)
    b = np.asarray(y_pred, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError(f"y_true and y_pred must be 1-D with equal length, got {a.shape} and {b.shape}")
    if a.size == 0:
        raise ValueError("cannot compute metrics on zero samples")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("metrics inputs must be finite")
    return a, b


# ---------------------------------------------------------------- training
@dataclass(frozen=True)
class TrainingResult:
    model: OverflowModel
    metrics: dict[str, dict[str, float]]      # split name -> metrics
    baseline_metrics: dict[str, dict[str, float]]   # predict-the-training-mean, same splits
    split_bins: dict[str, list[str]]
    n_examples: dict[str, int]
    n_skipped_insufficient_history: int


def train_overflow_model(
    config: TrainingConfig | None = None, records: Sequence[ReadingRecord] | None = None,
) -> TrainingResult:
    cfg = config or TrainingConfig()
    recs = list(records) if records is not None else generate_synthetic_readings(cfg.synthetic)
    validate_records(recs, cfg.synthetic.horizon_hours)

    ex = build_examples(recs, cfg.features)
    if ex.X.shape[0] == 0:
        raise ValueError("no training examples could be built from the records")
    bins = split_bins(ex.bin_ids, cfg.seed, cfg.train_frac, cfg.val_frac)
    ids = np.asarray(ex.bin_ids)
    masks = {name: np.isin(ids, members) for name, members in bins.items()}

    model = OverflowModel(cfg.params, cfg.features, cfg.synthetic.horizon_hours)
    model.fit(ex.X[masks["train"]], ex.y[masks["train"]],
              ex.X[masks["validation"]], ex.y[masks["validation"]])

    metrics: dict[str, dict[str, float]] = {}
    baseline: dict[str, dict[str, float]] = {}
    train_mean = float(ex.y[masks["train"]].mean())
    for name, m in masks.items():
        metrics[name] = regression_metrics(ex.y[m], model.predict(ex.X[m]))
        baseline[name] = regression_metrics(ex.y[m], np.full(int(m.sum()), train_mean))
    n_examples = {name: int(m.sum()) for name, m in masks.items()}

    model.training_info = _json_safe({
        "data": "synthetic",
        "seed": cfg.seed,
        "synthetic_config": {
            "seed": cfg.synthetic.seed, "n_bins": cfg.synthetic.n_bins,
            "n_days": cfg.synthetic.n_days, "start": cfg.synthetic.start.isoformat(),
            "horizon_hours": cfg.synthetic.horizon_hours,
            "sensor_noise_pct": cfg.synthetic.sensor_noise_pct,
            "missing_temperature_prob": cfg.synthetic.missing_temperature_prob,
        },
        "split": "by bin id (whole bins per split)",
        "split_bins": bins,
        "n_examples": n_examples,
        "n_skipped_insufficient_history": ex.n_skipped_insufficient_history,
        "metrics": metrics,
        "baseline_predict_train_mean_metrics": baseline,
        "metrics_note": "computed on SYNTHETIC data; not representative of real-world deployment",
    })
    return TrainingResult(model, metrics, baseline, bins, n_examples,
                          ex.n_skipped_insufficient_history)


def default_output_dir() -> Path:
    # .../src/safaisaathi_ai/prediction/overflow/training.py -> project root is parents[4]
    return Path(__file__).resolve().parents[4] / "models_store" / "trained" / "overflow_xgb"


def run_training(output_dir: str | Path | None = None, config: TrainingConfig | None = None,
                 dataset_csv: str | Path | None = None,
                 save_dataset_to: str | Path | None = None) -> TrainingResult:
    cfg = config or TrainingConfig()
    records = load_csv(dataset_csv, cfg.synthetic.horizon_hours) if dataset_csv else None
    if records is None:
        records = generate_synthetic_readings(cfg.synthetic)
        if save_dataset_to:
            save_csv(records, save_dataset_to)
    result = train_overflow_model(cfg, records)
    result.model.save(output_dir or default_output_dir())
    return result


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train the overflow-prediction XGBoost baseline "
                                             "on the deterministic SYNTHETIC dataset.")
    ap.add_argument("--output-dir", default=None,
                    help="default: models_store/trained/overflow_xgb")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--n-bins", type=int, default=SyntheticConfig().n_bins)
    ap.add_argument("--n-days", type=int, default=SyntheticConfig().n_days)
    ap.add_argument("--dataset-csv", default=None, help="train from a saved dataset instead")
    ap.add_argument("--save-dataset", default=None, help="also write the generated dataset (CSV)")
    args = ap.parse_args(argv)

    cfg = TrainingConfig(
        seed=args.seed,
        synthetic=SyntheticConfig(seed=args.seed, n_bins=args.n_bins, n_days=args.n_days))
    out = Path(args.output_dir) if args.output_dir else default_output_dir()
    result = run_training(out, cfg, args.dataset_csv, args.save_dataset)
    print(json.dumps(_json_safe({
        "saved_to": str(out), "n_examples": result.n_examples,
        "metrics": result.metrics, "baseline_predict_train_mean": result.baseline_metrics,
    }), indent=2))
    print("NOTE: trained and evaluated on SYNTHETIC data. These metrics are NOT representative "
          "of real-world deployment.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
