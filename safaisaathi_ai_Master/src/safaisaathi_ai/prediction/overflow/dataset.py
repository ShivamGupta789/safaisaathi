"""Deterministic SYNTHETIC development dataset for overflow prediction.

!! This data is synthetic. It is produced by a hand-written simulator, not measured from
!! real bins, so any metric computed on it says nothing about real-world accuracy. It
!! exists only so the pipeline can be built and tested end to end. Replace it with real
!! bin telemetry (labelled with observed time-to-overflow) before relying on the model.

Simulator (one independent random stream per bin, `default_rng([seed, bin_index])`):
  * each bin has one waste type and its own fill-speed multiplier;
  * the hidden "true" fill level rises by (base rate of the waste type) x (hour-of-day
    profile with morning and evening peaks) x (weekend factor) x (temperature factor,
    organic waste only) x (bin multiplier) x (small random noise) per hour;
  * a fill cycle ends when the true level reaches 100 %; the next cycle restarts at
    0-10 % (as if the bin were emptied). The label is therefore the time to overflow of
    the UNCOLLECTED bin, which is what a real label would also need to represent;
  * readings are hourly. The observed fill level is the true level plus Gaussian sensor
    noise, clipped to 0..100 and rounded to 0.01. Temperature is occasionally missing;
  * target `hours_to_overflow` = (time the true level crosses 100 %) - (reading time),
    capped at `horizon_hours`. It uses the simulated future, as every label must; the
    features never do (see features.py).

Timestamps are UTC and the simulator treats the UTC hour as the local hour.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from .features import TEMPERATURE_MAX_C, TEMPERATURE_MIN_C, WASTE_TYPES

COLUMNS: tuple[str, ...] = (
    "bin_id", "timestamp", "fill_pct", "waste_type", "temperature_c", "hours_to_overflow",
)

# Base fill speed in percentage points per hour (before the multipliers above).
BASE_RATE_PCT_PER_H: dict[str, float] = {
    "organic": 4.0, "mixed": 3.0, "plastic": 2.2, "paper": 1.8,
    "glass": 1.5, "metal": 1.4, "e-waste": 1.2,
}
_MAX_EXTRA_STEPS = 24 * 30   # how far past the window the last cycle may be simulated


def _hour_profile() -> np.ndarray:
    h = np.arange(24, dtype=float)
    raw = (0.5 + 1.0 * np.exp(-0.5 * ((h - 8.0) / 2.0) ** 2)
           + 1.2 * np.exp(-0.5 * ((h - 19.0) / 2.5) ** 2))
    return raw / raw.mean()


_HOUR_PROFILE = _hour_profile()


class DatasetValidationError(ValueError):
    """Raised when records or a dataset file break the dataset rules."""


@dataclass(frozen=True)
class ReadingRecord:
    bin_id: str
    timestamp: datetime
    fill_pct: float
    waste_type: str
    temperature_c: float | None
    hours_to_overflow: float


@dataclass(frozen=True)
class SyntheticConfig:
    seed: int = 42
    n_bins: int = 40
    n_days: int = 14
    start: datetime = datetime(2025, 1, 1, tzinfo=timezone.utc)
    horizon_hours: float = 72.0
    sensor_noise_pct: float = 0.5
    missing_temperature_prob: float = 0.1

    def __post_init__(self) -> None:
        if self.n_bins < 1 or self.n_days < 1:
            raise ValueError("n_bins and n_days must be >= 1")
        if self.start.tzinfo is None or self.start.utcoffset() != timedelta(0):
            raise ValueError("start must be a timezone-aware UTC datetime")
        if not math.isfinite(self.horizon_hours) or self.horizon_hours <= 0:
            raise ValueError("horizon_hours must be positive")
        if not math.isfinite(self.sensor_noise_pct) or self.sensor_noise_pct < 0:
            raise ValueError("sensor_noise_pct must be >= 0")
        if not 0.0 <= self.missing_temperature_prob <= 1.0:
            raise ValueError("missing_temperature_prob must be within 0..1")


def generate_synthetic_readings(config: SyntheticConfig | None = None) -> list[ReadingRecord]:
    """Same config -> identical records (ordered by bin, then time)."""
    cfg = config or SyntheticConfig()
    records: list[ReadingRecord] = []
    for i in range(cfg.n_bins):
        records.extend(_simulate_bin(i, cfg))
    return records


def _simulate_bin(index: int, cfg: SyntheticConfig) -> list[ReadingRecord]:
    rng = np.random.default_rng([cfg.seed, index])
    bin_id = f"synthetic_bin_{index + 1:03d}"
    wtype = WASTE_TYPES[index % len(WASTE_TYPES)]
    bin_mult = float(rng.lognormal(0.0, 0.25))
    n_emit = cfg.n_days * 24

    true_fill = float(rng.uniform(0.0, 40.0))
    pending: list[tuple[int, datetime, float, float | None]] = []
    rows: list[ReadingRecord] = []
    for k in range(n_emit + _MAX_EXTRA_STEPS):
        ts = cfg.start + timedelta(hours=k)
        # fixed number/order of random draws per step keeps the stream reproducible
        temp = 28.0 + 4.0 * math.sin(2 * math.pi * (ts.hour - 9) / 24.0) + float(rng.normal(0, 0.8))
        observed = float(np.clip(true_fill + rng.normal(0, cfg.sensor_noise_pct), 0.0, 100.0))
        temp_missing = float(rng.random()) < cfg.missing_temperature_prob
        rate_noise = float(rng.normal(0, 0.1))
        if k < n_emit:
            pending.append((k, ts, round(observed, 2), None if temp_missing else round(temp, 2)))

        rate = (BASE_RATE_PCT_PER_H[wtype] * bin_mult * float(_HOUR_PROFILE[ts.hour])
                * (1.2 if ts.weekday() >= 5 else 1.0)
                * (max(0.5, 1.0 + 0.03 * (temp - 28.0)) if wtype == "organic" else 1.0)
                * max(0.05, 1.0 + rate_noise))
        next_fill = true_fill + rate
        if next_fill >= 100.0:
            crossing = k + (100.0 - true_fill) / rate      # in hours since cfg.start
            for kk, tts, obs, tmp in pending:
                rows.append(ReadingRecord(
                    bin_id=bin_id, timestamp=tts, fill_pct=obs, waste_type=wtype,
                    temperature_c=tmp,
                    hours_to_overflow=round(min(crossing - kk, cfg.horizon_hours), 3)))
            pending = []
            if k + 1 >= n_emit:
                break
            true_fill = float(rng.uniform(0.0, 10.0))      # bin emptied, new cycle
        else:
            true_fill = next_fill
    # readings still pending here never overflowed within the simulated span: their label
    # would be censored, so they are dropped rather than invented.
    return rows


# ---------------------------------------------------------------- validation
def validate_records(records: list[ReadingRecord], horizon_hours: float = 72.0) -> None:
    """Raise DatasetValidationError on the first problem found."""
    if not records:
        raise DatasetValidationError("dataset is empty")
    last: dict[str, datetime] = {}
    for i, r in enumerate(records):
        def bad(msg: str) -> DatasetValidationError:
            return DatasetValidationError(f"record {i} (bin {r.bin_id!r}): {msg}")

        if not isinstance(r.bin_id, str) or not r.bin_id.strip():
            raise bad("bin_id must be a non-empty string")
        if not isinstance(r.timestamp, datetime) or r.timestamp.tzinfo is None \
                or r.timestamp.utcoffset() is None:
            raise bad("timestamp must be a timezone-aware datetime")
        if not _finite_in(r.fill_pct, 0.0, 100.0):
            raise bad(f"fill_pct must be within 0..100, got {r.fill_pct!r}")
        if r.waste_type not in WASTE_TYPES:
            raise bad(f"unknown waste_type {r.waste_type!r}")
        if r.temperature_c is not None and not _finite_in(
                r.temperature_c, TEMPERATURE_MIN_C, TEMPERATURE_MAX_C):
            raise bad(f"temperature_c out of range: {r.temperature_c!r}")
        if not _finite_in(r.hours_to_overflow, 0.0, horizon_hours):
            raise bad(f"hours_to_overflow must be within 0..{horizon_hours:g}, "
                      f"got {r.hours_to_overflow!r}")
        prev = last.get(r.bin_id)
        if prev is not None and r.timestamp <= prev:
            raise bad("timestamps must be strictly increasing per bin (duplicate or unsorted)")
        last[r.bin_id] = r.timestamp


def _finite_in(x: object, lo: float, hi: float) -> bool:
    return (isinstance(x, (int, float)) and not isinstance(x, bool)
            and math.isfinite(x) and lo <= x <= hi)


def to_columns(records: list[ReadingRecord]) -> dict[str, list]:
    return {c: [getattr(r, c) for r in records] for c in COLUMNS}


# ---------------------------------------------------------------- CSV
def save_csv(records: list[ReadingRecord], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for r in records:
            w.writerow([
                r.bin_id, r.timestamp.isoformat(), repr(r.fill_pct), r.waste_type,
                "" if r.temperature_c is None else repr(r.temperature_c),
                repr(r.hours_to_overflow),
            ])


def load_csv(path: str | Path, horizon_hours: float = 72.0) -> list[ReadingRecord]:
    """Load and validate a dataset written by `save_csv`."""
    with Path(path).open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise DatasetValidationError(
                f"expected columns {COLUMNS}, found {tuple(reader.fieldnames or ())}")
        records = []
        for line_no, row in enumerate(reader, start=2):
            try:
                records.append(ReadingRecord(
                    bin_id=row["bin_id"],
                    timestamp=datetime.fromisoformat(row["timestamp"]),
                    fill_pct=float(row["fill_pct"]),
                    waste_type=row["waste_type"],
                    temperature_c=float(row["temperature_c"]) if row["temperature_c"] != "" else None,
                    hours_to_overflow=float(row["hours_to_overflow"]),
                ))
            except (ValueError, TypeError) as e:
                raise DatasetValidationError(f"line {line_no}: {e}") from None
    validate_records(records, horizon_hours)
    return records
