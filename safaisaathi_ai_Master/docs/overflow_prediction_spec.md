# Overflow Prediction: Specification (Step 5, baseline)

Status: **UNVERIFIED until the XGBoost tests have been run** (see "Verification" below).
Code: `src/safaisaathi_ai/prediction/overflow/`. Tests: `tests/test_overflow_*.py`.

> **The model is a baseline trained on a SYNTHETIC dataset.** Its metrics describe how well
> it recovers a hand-written simulator, **not** how it would perform on real bins. Replace the
> data with real telemetry and retrain before relying on the numbers.

## 1. Purpose

Estimate how many hours until a bin reaches overflow (100 % full) so that the Priority
Engine and dispatchers can act earlier. Output goes into the existing
`OverflowPredictionResult` contract.

```
bin telemetry/history -> feature engineering -> XGBoost regression -> hours to overflow
                                                                      -> OverflowPredictionResult
```

## 2. Inputs

| Input | Rules |
|---|---|
| `bin_id` | non-empty string |
| `timestamp` | timezone-aware datetime: the "as-of" time of the current reading |
| `fill_pct` | finite number within 0..100 (bools and strings are rejected) |
| `history` | `FillReading`s of the same bin (or `(timestamp, fill_pct)` pairs), any order |
| `waste_type` | one of the `WasteClass` values (string or enum) |
| `temperature_c` | optional; `None`/NaN = unavailable (kept as missing, never imputed); otherwise -60..70 |

## 3. Features (17)

`fill_pct`, `fill_rate_last`, `fill_rate_3h`, `fill_rate_6h`, `fill_rate_24h`, `hour_sin`,
`hour_cos`, `dow_sin`, `dow_cos`, `temperature_c`, and a one-hot `waste_<type>` per waste class.

* **Fill rates** are percentage points per hour. `fill_rate_last` uses the latest earlier
  reading at least 15 minutes before the as-of time. `fill_rate_<w>h` uses the oldest earlier
  reading inside the last `w` hours (so it spans "up to w hours"); NaN if there is none.
* **Hour / day of week** are cyclical (sin, cos) in the configured UTC offset (default UTC).
* **Missing values** (`temperature_c`, an empty window) stay NaN; XGBoost handles them natively.

### Leakage rules

1. A row uses only readings **strictly before** its timestamp. Readings at or after it are
   ignored (and reported as a warning by the predictor); the label is never a feature.
2. Readings older than the longest window (24 h) are ignored.
3. If fill drops by 15 points or more between consecutive readings the bin was emptied: earlier
   readings belong to the previous fill cycle and are discarded.
4. Train/validation/test are split **by bin**, not by row (adjacent hourly rows of one cycle are
   near-duplicates and would leak). Tests check that truncating or tampering with later data
   never changes earlier feature rows.

### Insufficient history

If no earlier reading of the current fill cycle exists (none given, all stale, all too close
in time, or the bin was just emptied) `InsufficientHistoryError` is raised. History is never
fabricated. Invalid values raise `InvalidReadingError`. Both derive from `OverflowFeatureError`
(a `ValueError`); `OverflowPredictor.try_predict` returns `(None, reason)` instead of raising.

## 4. Synthetic dataset

`dataset.py`, `generate_synthetic_readings(SyntheticConfig())`, fixed seed 42, one random stream
per bin (`default_rng([seed, bin_index])`), so the same config always gives identical data.

* 40 bins x 14 days of hourly readings (13,440 rows), seven waste types, each with its own
  base fill speed, a bin-specific multiplier, morning/evening peaks, a weekend factor and (organic
  only) a temperature effect.
* Observed fill = hidden true fill + Gaussian sensor noise (clipped to 0..100); ~10 % of
  temperatures are missing.
* A cycle ends when the true fill reaches 100 %; the next starts at 0-10 %.
* Columns: `bin_id, timestamp, fill_pct, waste_type, temperature_c, hours_to_overflow`.
  History and fill rates are derived from the per-bin series by the feature code.
* `save_csv` / `load_csv` write and validate the dataset (CSV, git-ignored under `data/synthetic/`).

## 5. Model and target

* **Target:** `hours_to_overflow`, hours until the (uncollected) bin reaches 100 %, capped at
  `horizon_hours = 72`. A prediction equal to 72 means "at least 72 h".
* **Model:** `xgboost.XGBRegressor`, `reg:squarederror`, `tree_method=hist`, 300 trees, depth 4,
  learning rate 0.05, subsample/colsample 0.9, `n_jobs=1`, `random_state=42` (deterministic).
  Hyper-parameters are fixed; the validation split is reported, not used for tuning or early stopping.
* **Predictions** are clipped to `[0, 72]`.
* **Storage:** `models_store/trained/overflow_xgb/model.json` (native XGBoost JSON) +
  `metadata.json` (feature names/config, params, horizon, xgboost version, split, metrics, a
  synthetic-data disclaimer). The directory is git-ignored; nothing trained is committed.

## 6. Output contract

`OverflowPredictionResult(bin_id, overflow_probability=None, horizon_hours=72, risk_level, hours_to_full)`

* `hours_to_full`: the regression prediction.
* `risk_level`: a **fixed rule**, not learned: `< 6 h` high, `< 24 h` medium, else low
  (`RiskThresholds`, tune with operations).
* `overflow_probability`: **None**. A regression model has no calibrated probability and none is
  invented; there are no confidence scores or accuracy percentages anywhere.
* `predict_envelope()` wraps the result in `ResultEnvelope` with `model_version`
  (`overflow-xgb-synthetic-baseline-v1`) and warnings (always includes the synthetic-model notice).

### Contract change (the only one)

`OverflowPredictionResult.overflow_probability` was required; it is now `Probability | None = None`.
Reason: the regression baseline cannot honestly supply a probability. Existing behaviour is
unchanged (values still must be within 0..1; all other fields and `extra="forbid"` untouched).
The Priority Engine already maps `None` to "factor missing" and renormalises, so scores are
identical to passing no overflow result. Tests: `ContractIntegrationTests` in `test_overflow_model.py`.
**The Priority Engine does not use `hours_to_full` yet**; wiring it in is a separate step.

## 7. Evaluation

MAE and RMSE (hours) and R2, on train / validation / test, plus a "predict the training mean"
reference on the same splits. No accuracy percentage is reported (regression). R2 is NaN when a
split's target is constant.

## 8. Reproducing

```
pip install -r requirements.txt
python scripts/train_overflow_model.py                      # writes models_store/trained/overflow_xgb/
python scripts/train_overflow_model.py --seed 7 --n-bins 60 --output-dir /tmp/overflow_model
PYTHONPATH=src python -m safaisaathi_ai.prediction.overflow.training   # same, as a module
python -m pytest -q
```

```python
from safaisaathi_ai.prediction.overflow import OverflowPredictor
predictor = OverflowPredictor.load()                 # or OverflowPredictor.load("path/to/model_dir")
result = predictor.predict(bin_id="b1", timestamp=now, fill_pct=62.0,
                           history=fill_readings, waste_type="organic", temperature_c=31.0)
```

## 9. Limitations

* Synthetic data only: metrics reflect the simulator, not real bins; the simulator's structure
  (hourly readings, smooth cycles, one waste type per bin) is far cleaner than real telemetry.
* The label is "time to overflow if not collected". Real labels must be built from bins that were
  actually left to overflow or from fill curves extrapolated past collection events; collections
  inside the horizon censor real labels.
* Collections are detected only as a fall of >= 15 points between readings; partial emptying or
  sensor faults are not handled. Irregular or sparse reporting reduces what the windows can see.
* Hour/day features use UTC unless `utc_offset_minutes` is set; real data should use local time.
* No uncertainty estimates (no intervals, no probabilities).

## 10. Moving to real data

1. Export real `FillReading` + collection records and weather; build `hours_to_overflow` labels
   (see limitation above) as `ReadingRecord`s / the same CSV columns.
2. Set `FeatureConfig.utc_offset_minutes` (e.g. 330 for IST) and re-check window lengths against the
   real reporting interval.
3. Train with `run_training(dataset_csv=...)`, keep the by-bin split (consider a time-based hold-out
   too), compare against the mean and "current rate extrapolation" baselines, then consider
   tuning and, if wanted, quantile/interval models.
4. Only then consider feeding `hours_to_full` (or a calibrated probability) into the Priority Engine.

## Verification

Run `python -m pytest -q`. The tests in `tests/test_overflow_model.py` call the real `xgboost`
package. Until they have been run in an environment where it is installed, the XGBoost-dependent
parts of this feature are unverified.
