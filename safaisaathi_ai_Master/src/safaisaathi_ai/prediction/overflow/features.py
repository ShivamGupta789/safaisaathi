"""Leakage-safe feature engineering for overflow prediction.

One feature row describes one bin AT ONE MOMENT (`timestamp`, the "as-of" time). It is
built only from the reading taken at that moment and readings taken strictly BEFORE it:

  * readings at or after the as-of time are ignored (and counted in the result);
  * readings older than the longest window (`max(windows_hours)`) are ignored (stale);
  * if the fill level dropped by `collection_drop_pct` or more between two consecutive
    readings, the bin was emptied: everything before the drop belongs to a previous
    fill cycle and is discarded, so rates describe the CURRENT fill cycle only.

Nothing is fabricated: with no usable earlier reading, `InsufficientHistoryError` is
raised instead of guessing a rate. A missing temperature is passed on as NaN, which
XGBoost treats natively as "missing" (it is not imputed).

Fill rates are percentage points per hour. A window rate uses the OLDEST usable reading
inside that window, so it is measured over "up to w hours" (shorter early in a cycle).

This module only needs numpy; it deliberately imports neither pydantic nor xgboost.
Waste types are plain strings here; tests assert they match the shared `WasteClass`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Iterable, Sequence

import numpy as np

# Must equal [w.value for w in contracts.WasteClass] (enforced by a test).
WASTE_TYPES: tuple[str, ...] = (
    "plastic", "paper", "glass", "metal", "organic", "e-waste", "mixed",
)

TEMPERATURE_MIN_C = -60.0
TEMPERATURE_MAX_C = 70.0


class OverflowFeatureError(ValueError):
    """Base class for every input problem raised while building features."""


class InvalidReadingError(OverflowFeatureError):
    """A fill value, timestamp, waste type or temperature is invalid."""


class InsufficientHistoryError(OverflowFeatureError):
    """Not enough earlier readings (in the current fill cycle) to compute a fill rate."""


@dataclass(frozen=True)
class FeatureConfig:
    windows_hours: tuple[float, ...] = (3.0, 6.0, 24.0)
    collection_drop_pct: float = 15.0   # a fall of at least this much = bin was emptied
    min_span_hours: float = 0.25        # earlier readings closer than this are not rate anchors
    utc_offset_minutes: int = 0         # offset used for hour/day-of-week features

    def __post_init__(self) -> None:
        w = tuple(float(x) for x in self.windows_hours)
        object.__setattr__(self, "windows_hours", w)
        if not w or any(not math.isfinite(x) or x <= 0 for x in w):
            raise ValueError("windows_hours must be a non-empty list of positive numbers")
        if list(w) != sorted(set(w)):
            raise ValueError("windows_hours must be strictly increasing")
        if not math.isfinite(self.collection_drop_pct) or self.collection_drop_pct <= 0:
            raise ValueError("collection_drop_pct must be positive")
        if not math.isfinite(self.min_span_hours) or self.min_span_hours <= 0:
            raise ValueError("min_span_hours must be positive")
        if not isinstance(self.utc_offset_minutes, int) or abs(self.utc_offset_minutes) > 14 * 60:
            raise ValueError("utc_offset_minutes must be an int within +-840")

    @property
    def lookback_hours(self) -> float:
        return self.windows_hours[-1]

    def to_dict(self) -> dict[str, Any]:
        return {
            "windows_hours": list(self.windows_hours),
            "collection_drop_pct": self.collection_drop_pct,
            "min_span_hours": self.min_span_hours,
            "utc_offset_minutes": self.utc_offset_minutes,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FeatureConfig":
        return cls(
            windows_hours=tuple(d["windows_hours"]),
            collection_drop_pct=d["collection_drop_pct"],
            min_span_hours=d["min_span_hours"],
            utc_offset_minutes=d["utc_offset_minutes"],
        )


DEFAULT_FEATURE_CONFIG = FeatureConfig()


def feature_names(config: FeatureConfig = DEFAULT_FEATURE_CONFIG) -> tuple[str, ...]:
    return (
        ("fill_pct", "fill_rate_last")
        + tuple(f"fill_rate_{w:g}h" for w in config.windows_hours)
        + ("hour_sin", "hour_cos", "dow_sin", "dow_cos", "temperature_c")
        + tuple(f"waste_{t}" for t in WASTE_TYPES)
    )


FEATURE_NAMES: tuple[str, ...] = feature_names()


@dataclass(frozen=True)
class FeatureRow:
    values: np.ndarray            # float64, order == `names`, NaN = missing
    names: tuple[str, ...]
    n_history_used: int           # earlier readings of the current fill cycle that were used
    n_ignored_not_prior: int      # history readings at/after the as-of time (never used)
    n_ignored_stale: int          # history readings older than the longest window
    collection_detected: bool     # earlier readings were dropped because the bin was emptied


# ---------------------------------------------------------------- validation
def check_fill_pct(value: Any, name: str = "fill_pct") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise InvalidReadingError(f"{name} must be a number, got {type(value).__name__}")
    x = float(value)
    if not math.isfinite(x):
        raise InvalidReadingError(f"{name} must be finite, got {value!r}")
    if x < 0.0 or x > 100.0:
        raise InvalidReadingError(f"{name} must be within 0..100, got {x}")
    return x


def check_timestamp(value: Any, name: str = "timestamp") -> datetime:
    if not isinstance(value, datetime):
        raise InvalidReadingError(f"{name} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise InvalidReadingError(f"{name} must be timezone-aware")
    return value


def normalize_waste_type(value: Any) -> str:
    if isinstance(value, Enum):
        value = value.value
    if not isinstance(value, str):
        raise InvalidReadingError(f"waste_type must be a string, got {type(value).__name__}")
    v = value.strip().lower()
    if v not in WASTE_TYPES:
        raise InvalidReadingError(f"unknown waste_type {value!r}; expected one of {WASTE_TYPES}")
    return v


def check_temperature(value: Any) -> float:
    """None / NaN means 'not available' and returns NaN. Anything else must be plausible."""
    if value is None:
        return math.nan
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise InvalidReadingError(f"temperature_c must be a number or None, got {type(value).__name__}")
    x = float(value)
    if math.isnan(x):
        return math.nan
    if math.isinf(x) or x < TEMPERATURE_MIN_C or x > TEMPERATURE_MAX_C:
        raise InvalidReadingError(
            f"temperature_c must be within {TEMPERATURE_MIN_C}..{TEMPERATURE_MAX_C}, got {x}")
    return x


def _coerce_history(history: Iterable[Any] | None) -> list[tuple[datetime, float]]:
    if history is None:
        return []
    out: list[tuple[datetime, float]] = []
    for i, item in enumerate(history):
        try:
            ts, fill = item
        except (TypeError, ValueError):
            raise InvalidReadingError(f"history[{i}] must be a (timestamp, fill_pct) pair") from None
        try:
            out.append((check_timestamp(ts, "timestamp"), check_fill_pct(fill)))
        except InvalidReadingError as e:
            raise InvalidReadingError(f"history[{i}]: {e}") from None
    return out


def _hours(later: datetime, earlier: datetime) -> float:
    return (later - earlier).total_seconds() / 3600.0


# ---------------------------------------------------------------- features
def build_feature_row(
    timestamp: datetime,
    fill_pct: float,
    history: Sequence[Any] | None,
    waste_type: Any,
    temperature_c: Any = None,
    config: FeatureConfig = DEFAULT_FEATURE_CONFIG,
) -> FeatureRow:
    """Build the feature row for the reading (`timestamp`, `fill_pct`).

    `history` is a sequence of (timestamp, fill_pct) pairs in any order; readings that are
    not strictly earlier than `timestamp` are ignored, never used.
    """
    t = check_timestamp(timestamp)
    fill = check_fill_pct(fill_pct)
    wtype = normalize_waste_type(waste_type)
    temp = check_temperature(temperature_c)
    hist = _coerce_history(history)

    not_prior = [h for h in hist if h[0] >= t]
    prior = [h for h in hist if h[0] < t]
    fresh = [h for h in prior if _hours(t, h[0]) <= config.lookback_hours]
    n_stale = len(prior) - len(fresh)
    fresh.sort(key=lambda h: h[0])   # stable: equal timestamps keep the order given

    seq = fresh + [(t, fill)]
    start = 0
    for i in range(1, len(seq)):
        if seq[i][1] < seq[i - 1][1] - config.collection_drop_pct:
            start = i                # bin emptied between i-1 and i: new fill cycle at i
    cycle_prior = seq[start:-1]

    usable = [h for h in cycle_prior if _hours(t, h[0]) >= config.min_span_hours]
    if not usable:
        if not hist:
            why = "no history was provided"
        elif not fresh:
            why = (f"no earlier reading within the last {config.lookback_hours:g} h "
                   f"({n_stale} stale, {len(not_prior)} not earlier than the as-of time)")
        elif start > 0 and not cycle_prior:
            why = "the bin was emptied at the latest reading; no earlier reading in this fill cycle"
        else:
            why = f"no earlier reading at least {config.min_span_hours:g} h before the as-of time"
        raise InsufficientHistoryError(f"insufficient history: {why}")

    last_ts, last_fill = usable[-1]
    rate_last = (fill - last_fill) / _hours(t, last_ts)
    rates = []
    for w in config.windows_hours:
        in_window = [h for h in usable if _hours(t, h[0]) <= w]
        if in_window:
            old_ts, old_fill = in_window[0]
            rates.append((fill - old_fill) / _hours(t, old_ts))
        else:
            rates.append(math.nan)

    local = t.astimezone(timezone(timedelta(minutes=config.utc_offset_minutes)))
    hour_frac = local.hour + local.minute / 60.0 + local.second / 3600.0
    dow = local.weekday()
    values = [
        fill, rate_last, *rates,
        math.sin(2 * math.pi * hour_frac / 24.0), math.cos(2 * math.pi * hour_frac / 24.0),
        math.sin(2 * math.pi * dow / 7.0), math.cos(2 * math.pi * dow / 7.0),
        temp,
        *[1.0 if wtype == w else 0.0 for w in WASTE_TYPES],
    ]
    return FeatureRow(
        values=np.asarray(values, dtype=np.float64),
        names=feature_names(config),
        n_history_used=len(usable),
        n_ignored_not_prior=len(not_prior),
        n_ignored_stale=n_stale,
        collection_detected=start > 0,
    )
