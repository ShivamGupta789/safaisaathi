"""Dynamic Priority Engine: deterministic, rule-based, 0-100 weighted score.

score = 100 * sum(weight * sub_score) / sum(weight of available factors), then raised to
any applicable safety floor. All numbers come from configs/priority.yaml.
No ML, no randomness, and no clock: `as_of` is always passed in explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from typing import Iterable

from safaisaathi_ai.contracts import PriorityLevel, WasteClass

from .config import PriorityConfig, load_priority_config
from .interpolation import interpolate
from .models import (
    BinPriorityInput, RankingResult, RequestPriorityInput, ScoredItem, UnscoredItem,
)


@dataclass(frozen=True)
class _Factor:
    sub_score: float   # 0..1
    text: str          # reason text without the points, e.g. "Fill level 92%"


def _hours(later: datetime, earlier: datetime) -> float:
    return (later - earlier).total_seconds() / 3600.0


def round_half_up(x: float, decimals: int) -> float:
    """Round half up on the value rounded to 9 places first (no float-tie surprises)."""
    d = Decimal(repr(round(x, 9)))
    return float(d.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP))


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


class PriorityEngine:
    def __init__(self, config: PriorityConfig | None = None) -> None:
        self.config = config or load_priority_config()

    # ------------------------------------------------------------------ public
    def score_bin(self, inp: BinPriorityInput, as_of: datetime) -> ScoredItem | UnscoredItem:
        self._check_as_of(as_of)
        cfg = self.config
        b = inp.bin
        if inp.overflow is not None and inp.overflow.bin_id != b.bin_id:
            raise ValueError(f"overflow result is for bin {inp.overflow.bin_id}, not {b.bin_id}")

        fill, readings = self._fresh_fill(inp, as_of)
        cls, hazard = self._resolve_class(inp.waste_class, inp.hazard_flag, b.bin_type)

        factors: dict[str, _Factor | None] = {
            "fill_level": self._fill_level(fill),
            "overflow_risk": self._probability(
                inp.overflow.overflow_probability if inp.overflow else None,
                "Predicted overflow risk"),
            "fill_rate": self._fill_rate(fill, readings, as_of),
            "waiting_time": self._bin_waiting(inp, as_of),
            "quantity": self._bin_quantity(fill, b.capacity_l),
            "waste_type": self._waste_type(cls, hazard),
            "location_risk": self._location(b.zone_type),
        }
        floors = []
        if fill is not None:
            f = cfg.floor("bin_full")
            if fill >= float(f["min_fill_pct"]):
                floors.append((float(f["min_score"]), str(f["text"])))
            f = cfg.floor("bin_ewaste")
            if cls == WasteClass.E_WASTE and fill >= float(f["min_fill_pct"]):
                floors.append((float(f["min_score"]), str(f["text"])))
        return self._finish(b.bin_id, "bin", factors, floors)

    def score_request(
        self, inp: RequestPriorityInput, as_of: datetime
    ) -> ScoredItem | UnscoredItem:
        self._check_as_of(as_of)
        cfg = self.config
        r = inp.request
        if inp.sla_risk is not None and inp.sla_risk.request_id != r.request_id:
            raise ValueError(
                f"SLA result is for request {inp.sla_risk.request_id}, not {r.request_id}")
        if r.status.strip().lower() in cfg.closed_request_statuses:
            return UnscoredItem(r.request_id, "request", f"request is closed (status: {r.status})")

        cls, hazard = self._resolve_class(inp.waste_class, inp.hazard_flag, r.category)
        sla = inp.sla_risk
        factors: dict[str, _Factor | None] = {
            "sla_risk": self._probability(sla.breach_probability if sla else None,
                                          "SLA breach risk"),
            "waiting_time": self._request_waiting(r.created_at, as_of),
            "quantity": self._severity(r.severity),
            "waste_type": self._waste_type(cls, hazard),
            "location_risk": self._location(inp.zone_type),
        }
        floors = []
        if sla is not None:
            f = cfg.floor("request_past_sla")
            past = sla.hours_remaining is not None and sla.hours_remaining <= float(
                f["max_hours_remaining"])
            if past or sla.breach_probability >= float(f["min_breach_probability"]):
                floors.append((float(f["min_score"]), str(f["text"])))
        return self._finish(r.request_id, "request", factors, floors)

    def score_items(
        self, items: Iterable[BinPriorityInput | RequestPriorityInput], as_of: datetime
    ) -> list[ScoredItem | UnscoredItem]:
        out: list[ScoredItem | UnscoredItem] = []
        for it in items:
            if isinstance(it, BinPriorityInput):
                out.append(self.score_bin(it, as_of))
            elif isinstance(it, RequestPriorityInput):
                out.append(self.score_request(it, as_of))
            else:
                raise TypeError(f"unsupported priority input: {type(it).__name__}")
        return out

    def rank_items(
        self, items: Iterable[BinPriorityInput | RequestPriorityInput], as_of: datetime
    ) -> RankingResult:
        """Score a batch. Rank = score desc, then item_id asc; unscored items get no rank."""
        scored, unscored = [], []
        for res in self.score_items(items, as_of):
            (scored if isinstance(res, ScoredItem) else unscored).append(res)
        scored.sort(key=lambda s: (-s.score, s.item_id, s.item_type))
        ranked = [s.to_result(i) for i, s in enumerate(scored, start=1)]
        return RankingResult(ranked=ranked, unscored=unscored)

    # ------------------------------------------------------------ core scoring
    def _finish(
        self, item_id: str, item_type: str, factors: dict[str, _Factor | None],
        floors: list[tuple[float, str]],
    ) -> ScoredItem | UnscoredItem:
        cfg = self.config
        weights = cfg.weights(item_type)
        available = {k: f for k, f in factors.items() if f is not None}
        missing = [k for k in weights if k not in available]
        avail_w = sum(weights[k] for k in available)

        if not any(a in available for a in cfg.anchors(item_type)):
            need = " or ".join(cfg.label(a) for a in cfg.anchors(item_type))
            return UnscoredItem(item_id, item_type, f"missing anchor input (needs {need})", missing)
        if avail_w < cfg.min_available_weight:
            return UnscoredItem(
                item_id, item_type,
                f"available weight {avail_w:g} is below the minimum {cfg.min_available_weight:g}",
                missing)

        points = {k: 100.0 * weights[k] * f.sub_score / avail_w for k, f in available.items()}
        raw = sum(points.values())
        floor_min = max((m for m, _ in floors), default=0.0)
        final = round_half_up(max(raw, floor_min), cfg.score_decimals)

        shown = sorted(
            (k for k in weights if k in points and points[k] >= cfg.min_reason_points),
            key=lambda k: -points[k])[: cfg.max_factor_reasons]  # stable: config order on ties
        reasons = [f"{available[k].text} ({round_half_up(points[k], 1):+.1f} pts)" for k in shown]
        for m, text in floors:
            if m > raw:
                reasons.append(f"Safety rule: {text} → minimum score {m:g}")
        if missing:
            names = ", ".join(cfg.label(k) for k in missing)
            reasons.append(f"Based on {len(available)} of {len(weights)} factors; missing: {names}")

        return ScoredItem(
            item_id=item_id, item_type=item_type, score=final,
            priority_level=self._level(final), reasons=reasons,
            available_weight=avail_w, missing_factors=missing, contributions=points,
            floor_applied=floor_min > raw,
        )

    def _level(self, score: float) -> PriorityLevel:
        critical, high, medium = self.config.level_thresholds()
        if score >= critical:
            return PriorityLevel.CRITICAL
        if score >= high:
            return PriorityLevel.HIGH
        if score >= medium:
            return PriorityLevel.MEDIUM
        return PriorityLevel.LOW

    # ----------------------------------------------------------------- factors
    def _fresh_fill(self, inp: BinPriorityInput, as_of: datetime):
        """Latest fill % (None if absent or stale) and the bin's usable readings."""
        readings = sorted(
            (r for r in inp.fill_readings
             if r.bin_id == inp.bin.bin_id and r.timestamp <= as_of),
            key=lambda r: r.timestamp)
        if not readings:
            return None, readings
        latest = readings[-1]
        if _hours(as_of, latest.timestamp) > self.config.bin_setting("stale_fill_hours"):
            return None, readings
        return latest.fill_pct, readings

    def _fill_level(self, fill: float | None) -> _Factor | None:
        if fill is None:
            return None
        s = interpolate(self.config.curve("fill_level_pct"), fill)
        return _Factor(_clamp01(s), f"Fill level {fill:.0f}%")

    def _fill_rate(self, fill, readings, as_of: datetime) -> _Factor | None:
        if fill is None:
            return None
        window = self.config.bin_setting("fill_rate_window_hours")
        recent = [r for r in readings if _hours(as_of, r.timestamp) <= window]
        if len(recent) < self.config.bin_setting("fill_rate_min_readings"):
            return None
        first, last = recent[0], recent[-1]
        span = _hours(last.timestamp, first.timestamp)
        if span <= 0:
            return None
        rate = (last.fill_pct - first.fill_pct) / span
        s = interpolate(self.config.curve("fill_rate_pct_per_hour"), rate)
        return _Factor(_clamp01(s), f"Fill rate {rate:.1f}%/h")

    def _bin_waiting(self, inp: BinPriorityInput, as_of: datetime) -> _Factor | None:
        times = [c.collected_at for c in inp.collections
                 if c.bin_id == inp.bin.bin_id and c.collected_at <= as_of]
        if not times:
            return None
        h = _hours(as_of, max(times))
        s = interpolate(self.config.curve("waiting_hours_bin"), h)
        return _Factor(_clamp01(s), f"Waiting time {h:.0f} h")

    def _bin_quantity(self, fill: float | None, capacity_l: float | None) -> _Factor | None:
        if fill is None or capacity_l is None:
            return None
        kg = fill / 100.0 * capacity_l * self.config.bin_setting("density_kg_per_l")
        s = interpolate(self.config.curve("quantity_kg_bin"), kg)
        return _Factor(_clamp01(s), f"Quantity ≈{kg:.0f} kg")

    def _request_waiting(self, created_at: datetime, as_of: datetime) -> _Factor | None:
        h = max(0.0, _hours(as_of, created_at))
        s = interpolate(self.config.curve("waiting_hours_request"), h)
        return _Factor(_clamp01(s), f"Waiting time {h:.0f} h")

    def _severity(self, severity: str | None) -> _Factor | None:
        if severity is None:
            return None
        key = severity.strip().lower()
        table = self.config.table("severity_scores")
        if key not in table:
            return None
        return _Factor(table[key], f"Severity {key}")

    @staticmethod
    def _probability(p: float | None, label: str) -> _Factor | None:
        if p is None:
            return None
        return _Factor(_clamp01(p), f"{label} {p * 100:.0f}%")

    def _location(self, zone_type: str | None) -> _Factor | None:
        if zone_type is None:
            return None
        key = zone_type.strip().lower()
        table = self.config.table("location_scores")
        if key not in table:
            return None
        return _Factor(table[key], f"Location: {key} zone")

    def _resolve_class(
        self, given: WasteClass | None, hazard_flag: bool, raw_value: str | None
    ) -> tuple[WasteClass | None, bool]:
        """Hazard => e-waste; else the supplied class; else vocabulary lookup (or None)."""
        if hazard_flag:
            return WasteClass.E_WASTE, True
        if given is not None:
            return given, False
        if raw_value is not None:
            mapped = self.config.waste_class_vocabulary.get(raw_value.strip().lower())
            if mapped is not None:
                return WasteClass(mapped), False
        return None, False

    def _waste_type(self, cls: WasteClass | None, hazard: bool) -> _Factor | None:
        if cls is None:
            return None
        score = self.config.table("waste_type_scores").get(cls.value)
        if score is None:
            return None
        text = "E-waste (hazardous)" if hazard else f"Waste type {cls.value}"
        return _Factor(score, text)

    @staticmethod
    def _check_as_of(as_of: datetime) -> None:
        if not isinstance(as_of, datetime) or as_of.tzinfo is None or as_of.utcoffset() is None:
            raise ValueError("as_of must be a timezone-aware datetime")
