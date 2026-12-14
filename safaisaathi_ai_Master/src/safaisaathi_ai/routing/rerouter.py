"""Dynamic Re-routing Engine for SafaiSaathi.

Recalculates ONLY the remaining portion of an active waste collection route
when real-world conditions change (road blocked, vehicle breakdown, capacity change,
new critical bin, stop unavailable, vehicle deviation).
Completed stops are strictly preserved and never recalculated.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Sequence
import uuid

from safaisaathi_ai.contracts.common import (
    LatLng,
    PriorityLevel,
    ResultEnvelope,
    WasteClass,
)
from safaisaathi_ai.contracts.entities import Bin, Vehicle
from safaisaathi_ai.contracts.history import FillReading
from safaisaathi_ai.contracts.outputs import DynamicRerouteResult, Route, RouteStop, SkippedStopInfo
from safaisaathi_ai.priority.engine import PriorityEngine
from safaisaathi_ai.priority.models import BinPriorityInput, ScoredItem
from safaisaathi_ai.routing.distance import (
    estimate_duration_minutes,
    haversine_distance_km,
    haversine_distance_meters,
)
from safaisaathi_ai.routing.models import (
    RerouteInput,
    RerouteTrigger,
    RerouteTriggerType,
    StopCandidate,
)
from safaisaathi_ai.routing.optimizer import ORToolsOptimizer

DEFAULT_DEPOT_LOCATION = LatLng(lat=20.0000, lng=77.0000)
MODEL_VERSION = "dynamic-reroute-v1"


class DynamicRerouter:
    """Service that manages dynamic re-routing of active collection vehicles."""

    def __init__(
        self,
        optimizer: ORToolsOptimizer | None = None,
        priority_engine: PriorityEngine | None = None,
        default_depot_location: LatLng | None = None,
    ) -> None:
        self.optimizer = optimizer or ORToolsOptimizer()
        self.priority_engine = priority_engine or PriorityEngine()
        self.default_depot_location = default_depot_location or DEFAULT_DEPOT_LOCATION

    def reroute(self, inp: RerouteInput) -> DynamicRerouteResult:
        """Perform deterministic dynamic rerouting on an active route."""
        # 0. Validate and establish baseline parameters
        if not inp.vehicle:
            raise ValueError("vehicle is required for rerouting")

        as_of = inp.as_of or datetime(2025, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
        if as_of.tzinfo is None:
            raise ValueError("as_of datetime must be timezone-aware")

        depot_loc = inp.depot_location or self.default_depot_location
        warnings: list[str] = []
        skipped_stops: list[SkippedStopInfo] = []

        # 1. Identify completed and remaining stops from current route
        completed_stops: list[RouteStop] = list(inp.completed_stops)
        completed_stop_ids = {s.stop_id for s in completed_stops}

        if inp.remaining_stops:
            remaining_raw = list(inp.remaining_stops)
        else:
            # Derive remaining from current route excluding already completed
            remaining_raw = [s for s in inp.current_route.stops if s.stop_id not in completed_stop_ids]

        # 2. Trigger detection
        detected_triggers = self._detect_triggers(inp, remaining_raw, as_of)
        all_triggers = list(inp.triggers) + [
            t for t in detected_triggers if not any(existing.trigger_type == t.trigger_type for existing in inp.triggers)
        ]

        if not all_triggers:
            # No condition to reroute
            return DynamicRerouteResult(
                reroute_id=f"reroute_{uuid.uuid5(uuid.NAMESPACE_DNS, str(inp.current_route.vehicle_id)).hex[:8]}",
                triggered=False,
                trigger_type="NONE",
                trigger_reason="No rerouting condition detected; preserving active route",
                vehicle_id=inp.vehicle.vehicle_id,
                previous_route=inp.current_route,
                updated_route=inp.current_route,
                completed_stops=completed_stops,
                remaining_stops=remaining_raw,
                added_stops=[],
                skipped_stops=[],
                total_distance=inp.current_route.distance_km,
                estimated_duration=inp.current_route.duration_min,
                capacity_used=0.0,
                capacity_remaining=inp.vehicle.capacity_kg,
                rerouted_at=as_of,
                warnings=["No trigger detected; original route maintained."],
            )

        trigger_types_str = ", ".join(t.trigger_type.value for t in all_triggers)
        trigger_reasons_str = "; ".join(t.reason for t in all_triggers)

        # 3. Check vehicle availability and assignment
        is_vehicle_down = any(t.trigger_type == RerouteTriggerType.VEHICLE_UNAVAILABLE for t in all_triggers) or (
            inp.vehicle.status and inp.vehicle.status.lower() in {"unavailable", "breakdown", "maintenance"}
        )

        active_vehicle = inp.vehicle
        if is_vehicle_down:
            replacement = self._select_replacement_vehicle(inp.available_vehicles, inp.vehicle.vehicle_id)
            if replacement is None:
                # No feasible replacement vehicle exists -> cannot reroute
                for s in remaining_raw:
                    skipped_stops.append(
                        SkippedStopInfo(
                            stop_id=s.stop_id,
                            reason=f"Vehicle {inp.vehicle.vehicle_id} is unavailable and no replacement vehicle was found",
                            demand_kg=inp.stop_demands.get(s.stop_id, 0.0),
                            priority_score=inp.stop_priorities.get(s.stop_id),
                        )
                    )
                for s in inp.new_urgent_stops:
                    skipped_stops.append(
                        SkippedStopInfo(
                            stop_id=s.stop_id,
                            reason=f"Vehicle {inp.vehicle.vehicle_id} is unavailable and no replacement vehicle was found",
                            demand_kg=s.demand_kg,
                            priority_score=s.priority_score,
                        )
                    )
                return DynamicRerouteResult(
                    reroute_id=f"reroute_{uuid.uuid5(uuid.NAMESPACE_DNS, f'{active_vehicle.vehicle_id}_{as_of.isoformat()}').hex[:8]}",
                    triggered=True,
                    trigger_type=trigger_types_str,
                    trigger_reason=f"Vehicle {inp.vehicle.vehicle_id} unavailable; no replacement vehicle available",
                    vehicle_id=inp.vehicle.vehicle_id,
                    previous_route=inp.current_route,
                    updated_route=None,
                    completed_stops=completed_stops,
                    remaining_stops=[],
                    added_stops=[],
                    skipped_stops=skipped_stops,
                    total_distance=0.0,
                    estimated_duration=0.0,
                    capacity_used=0.0,
                    capacity_remaining=0.0,
                    rerouted_at=as_of,
                    warnings=[f"Vehicle {inp.vehicle.vehicle_id} is unavailable and no replacement vehicle was found."],
                )
            else:
                warnings.append(
                    f"Vehicle {inp.vehicle.vehicle_id} was unavailable. Replaced with vehicle {replacement.vehicle_id} (capacity: {replacement.capacity_kg} kg)."
                )
                active_vehicle = replacement

        # 4. Filter unavailable stops
        unavailable_ids = set(inp.unavailable_stops)
        remaining_filtered: list[RouteStop] = []
        for s in remaining_raw:
            if s.stop_id in unavailable_ids:
                demand = inp.stop_demands.get(s.stop_id, 0.0)
                priority = inp.stop_priorities.get(s.stop_id)
                skipped_stops.append(
                    SkippedStopInfo(
                        stop_id=s.stop_id,
                        reason=f"Stop {s.stop_id} is unavailable",
                        demand_kg=demand,
                        priority_score=priority,
                    )
                )
                warnings.append(f"Stop {s.stop_id} removed because it was reported unavailable.")
            else:
                remaining_filtered.append(s)

        # 5. Process newly added urgent stops and score priority if needed
        added_candidates: list[StopCandidate] = []
        added_stops_tracker: list[RouteStop] = []

        seen_stop_ids = set(completed_stop_ids)
        for s in remaining_filtered:
            seen_stop_ids.add(s.stop_id)

        for urgent in inp.new_urgent_stops:
            if urgent.stop_id in seen_stop_ids:
                warnings.append(f"Urgent stop '{urgent.stop_id}' duplicate or already visited; skipped.")
                continue

            scored_urgent = self._ensure_priority_scored(urgent, as_of)
            seen_stop_ids.add(scored_urgent.stop_id)
            added_candidates.append(scored_urgent)
            added_stops_tracker.append(
                RouteStop(
                    stop_id=scored_urgent.stop_id,
                    location=scored_urgent.location,
                )
            )

        # 6. Build Candidate List for Remaining Stops
        # Convert remaining_filtered to StopCandidate objects
        candidate_stops: list[StopCandidate] = []
        duplicate_check: set[str] = set()

        for s in remaining_filtered:
            if s.stop_id in duplicate_check:
                warnings.append(f"Duplicate stop ID '{s.stop_id}' detected in remaining route; omitted duplicate.")
                continue
            duplicate_check.add(s.stop_id)

            loc = s.location or inp.stop_locations.get(s.stop_id) or depot_loc
            demand = inp.stop_demands.get(s.stop_id, 0.0)
            priority = inp.stop_priorities.get(s.stop_id, 50.0)

            candidate_stops.append(
                StopCandidate(
                    stop_id=s.stop_id,
                    location=loc,
                    demand_kg=demand,
                    priority_score=priority,
                )
            )

        # Combine with newly added urgent stops
        candidate_stops.extend(added_candidates)

        # 7. Calculate completed load and effective vehicle capacity
        completed_load_kg = 0.0
        for s in completed_stops:
            if s.load_after_kg is not None:
                completed_load_kg = s.load_after_kg
            else:
                completed_load_kg += inp.stop_demands.get(s.stop_id, 0.0)

        if inp.vehicle_remaining_capacity is not None:
            effective_capacity = max(0.0, float(inp.vehicle_remaining_capacity))
        else:
            effective_capacity = max(0.0, float(active_vehicle.capacity_kg) - completed_load_kg)

        # Pre-filter any single stop whose individual demand strictly exceeds effective capacity
        feasible_candidates: list[StopCandidate] = []
        for cand in candidate_stops:
            if cand.demand_kg > effective_capacity:
                skipped_stops.append(
                    SkippedStopInfo(
                        stop_id=cand.stop_id,
                        reason=f"Stop demand ({cand.demand_kg} kg) exceeds remaining vehicle capacity ({effective_capacity} kg)",
                        demand_kg=cand.demand_kg,
                        priority_score=cand.priority_score,
                    )
                )
                warnings.append(
                    f"Stop {cand.stop_id} deferred: demand {cand.demand_kg} kg exceeds vehicle remaining capacity {effective_capacity} kg."
                )
            else:
                feasible_candidates.append(cand)

        # 8. Determine start and end locations for remaining route optimization
        start_location = depot_loc
        if inp.current_vehicle_location is not None:
            start_location = inp.current_vehicle_location
        elif completed_stops:
            last_completed = completed_stops[-1]
            if last_completed.location:
                start_location = last_completed.location
            elif last_completed.stop_id in inp.stop_locations:
                start_location = inp.stop_locations[last_completed.stop_id]

        end_location = depot_loc

        # 9. Execute OR-Tools Optimization for remaining portion
        opt_res = self.optimizer.optimize(
            start_location=start_location,
            end_location=end_location,
            candidate_stops=feasible_candidates,
            vehicle_capacity_kg=effective_capacity,
            blocked_edges=inp.blocked_edges,
            start_node_id="vehicle_pos",
            end_node_id=inp.depot_id,
        )

        for dropped_cand, drop_reason in opt_res.dropped_stops:
            skipped_stops.append(
                SkippedStopInfo(
                    stop_id=dropped_cand.stop_id,
                    reason=drop_reason,
                    demand_kg=dropped_cand.demand_kg,
                    priority_score=dropped_cand.priority_score,
                )
            )
            warnings.append(f"Stop {dropped_cand.stop_id} skipped: {drop_reason}")

        # 10. Assemble final updated route
        # Compute completed stops distance and duration
        completed_dist_km, completed_dur_min = self._calculate_path_metrics(
            stops=completed_stops,
            depot_location=depot_loc,
            stop_locations=inp.stop_locations,
        )

        remaining_route_stops: list[RouteStop] = []
        running_load = completed_load_kg
        curr_time = as_of

        # Build RouteStop objects for remaining stops with progressive ETAs and loads
        for cand in opt_res.ordered_stops:
            running_load += cand.demand_kg
            curr_time = curr_time + timedelta(minutes=self.optimizer.service_time_per_stop_min)
            remaining_route_stops.append(
                RouteStop(
                    stop_id=cand.stop_id,
                    eta=curr_time,
                    load_after_kg=round(running_load, 2),
                    location=cand.location,
                )
            )

        full_stops = completed_stops + remaining_route_stops
        total_distance = round(completed_dist_km + opt_res.distance_km, 4)
        total_duration = round(completed_dur_min + opt_res.duration_min, 2)
        capacity_remaining = max(0.0, round(active_vehicle.capacity_kg - running_load, 2))

        updated_route = Route(
            vehicle_id=active_vehicle.vehicle_id,
            stops=full_stops,
            distance_km=total_distance,
            duration_min=total_duration,
        )

        reroute_id_val = f"reroute_{uuid.uuid5(uuid.NAMESPACE_DNS, f'{active_vehicle.vehicle_id}_{as_of.isoformat()}_{len(full_stops)}').hex[:8]}"

        return DynamicRerouteResult(
            reroute_id=reroute_id_val,
            triggered=True,
            trigger_type=trigger_types_str,
            trigger_reason=trigger_reasons_str,
            vehicle_id=active_vehicle.vehicle_id,
            previous_route=inp.current_route,
            updated_route=updated_route,
            completed_stops=completed_stops,
            remaining_stops=remaining_route_stops,
            added_stops=added_stops_tracker,
            skipped_stops=skipped_stops,
            total_distance=total_distance,
            estimated_duration=total_duration,
            capacity_used=round(running_load, 2),
            capacity_remaining=capacity_remaining,
            rerouted_at=as_of,
            warnings=warnings,
        )

    def reroute_with_envelope(
        self,
        inp: RerouteInput,
        request_id: str = "reroute_req_1",
    ) -> ResultEnvelope[DynamicRerouteResult]:
        """Wrap dynamic rerouting result in a SafaiSaathi ResultEnvelope."""
        res = self.reroute(inp)
        return ResultEnvelope[DynamicRerouteResult](
            request_id=request_id,
            model_version=MODEL_VERSION,
            generated_at=res.rerouted_at,
            data=res,
            warnings=res.warnings,
        )

    # ----------------------------------------------------------------- Helpers
    def _detect_triggers(
        self,
        inp: RerouteInput,
        remaining_stops: Sequence[RouteStop],
        as_of: datetime,
    ) -> list[RerouteTrigger]:
        """Automatically detect conditions necessitating dynamic rerouting."""
        triggers: list[RerouteTrigger] = []

        # Road blocked trigger
        if inp.blocked_edges:
            triggers.append(
                RerouteTrigger(
                    trigger_type=RerouteTriggerType.ROAD_BLOCKED,
                    reason=f"{len(inp.blocked_edges)} road edge(s) reported blocked",
                    as_of=as_of,
                )
            )

        # Vehicle unavailable trigger
        if inp.vehicle.status and inp.vehicle.status.lower() in {"unavailable", "breakdown", "maintenance"}:
            triggers.append(
                RerouteTrigger(
                    trigger_type=RerouteTriggerType.VEHICLE_UNAVAILABLE,
                    reason=f"Vehicle {inp.vehicle.vehicle_id} is {inp.vehicle.status}",
                    as_of=as_of,
                )
            )

        # Capacity changed trigger
        if inp.vehicle_remaining_capacity is not None and inp.vehicle_remaining_capacity < inp.vehicle.capacity_kg:
            triggers.append(
                RerouteTrigger(
                    trigger_type=RerouteTriggerType.CAPACITY_CHANGED,
                    reason=f"Vehicle capacity reduced to {inp.vehicle_remaining_capacity} kg",
                    as_of=as_of,
                )
            )

        # Stop unavailable trigger
        if inp.unavailable_stops:
            triggers.append(
                RerouteTrigger(
                    trigger_type=RerouteTriggerType.STOP_UNAVAILABLE,
                    reason=f"{len(inp.unavailable_stops)} stop(s) unavailable",
                    as_of=as_of,
                )
            )

        # New urgent stop & bin critical trigger
        if inp.new_urgent_stops:
            has_critical = any(
                s.priority_level == PriorityLevel.CRITICAL or (s.priority_score and s.priority_score >= 80)
                for s in inp.new_urgent_stops
            )
            if has_critical:
                triggers.append(
                    RerouteTrigger(
                        trigger_type=RerouteTriggerType.BIN_CRITICAL,
                        reason=f"Critical bin reported with high urgency",
                        as_of=as_of,
                    )
                )
            else:
                triggers.append(
                    RerouteTrigger(
                        trigger_type=RerouteTriggerType.NEW_HIGH_PRIORITY_REQUEST,
                        reason=f"{len(inp.new_urgent_stops)} urgent stop(s) requested",
                        as_of=as_of,
                    )
                )

        # Vehicle deviation trigger
        if inp.current_vehicle_location is not None and remaining_stops:
            next_expected = remaining_stops[0].location
            if next_expected:
                dev_m = haversine_distance_meters(inp.current_vehicle_location, next_expected)
                if dev_m > inp.deviation_threshold_meters:
                    triggers.append(
                        RerouteTrigger(
                            trigger_type=RerouteTriggerType.VEHICLE_DEVIATION,
                            reason=f"Vehicle deviated by {dev_m:.1f}m from expected route position",
                            as_of=as_of,
                        )
                    )

        return triggers

    def _select_replacement_vehicle(
        self,
        available_vehicles: Sequence[Vehicle],
        current_vehicle_id: str,
    ) -> Vehicle | None:
        """Select a replacement vehicle deterministically."""
        candidates = [
            v for v in available_vehicles
            if v.vehicle_id != current_vehicle_id and (not v.status or v.status.lower() in {"available", "idle"})
        ]
        if not candidates:
            return None
        # Sort deterministically by descending capacity, then vehicle_id
        candidates.sort(key=lambda v: (-v.capacity_kg, v.vehicle_id))
        return candidates[0]

    def _ensure_priority_scored(self, urgent: StopCandidate, as_of: datetime) -> StopCandidate:
        """Compute priority using PriorityEngine if not already provided."""
        if urgent.priority_score is not None:
            return urgent

        # Build BinPriorityInput and score via existing PriorityEngine
        bin_obj = Bin(
            bin_id=urgent.stop_id,
            location=urgent.location,
            bin_type=urgent.bin_type or "community",
            capacity_l=1100,
            zone_type=urgent.zone_type or "market",
            status="active",
        )
        fill_readings = []
        fill_pct = urgent.fill_pct if urgent.fill_pct is not None else 92.0
        fill_readings.append(FillReading(bin_id=urgent.stop_id, timestamp=as_of, fill_pct=fill_pct))

        bin_inp = BinPriorityInput(
            bin=bin_obj,
            fill_readings=fill_readings,
            waste_class=urgent.waste_type or WasteClass.MIXED,
            hazard_flag=bool(urgent.waste_type == WasteClass.E_WASTE),
        )

        res = self.priority_engine.score_bin(bin_inp, as_of)
        if isinstance(res, ScoredItem):
            return urgent.model_copy(
                update={"priority_score": res.score, "priority_level": res.priority_level}
            )

        # Fallback default score if unscored
        return urgent.model_copy(update={"priority_score": 75.0, "priority_level": PriorityLevel.HIGH})

    def _calculate_path_metrics(
        self,
        stops: Sequence[RouteStop],
        depot_location: LatLng,
        stop_locations: dict[str, LatLng],
    ) -> tuple[float, float]:
        """Compute historical distance and duration for completed stops."""
        if not stops:
            return 0.0, 0.0

        coords = [depot_location]
        for s in stops:
            loc = s.location or stop_locations.get(s.stop_id) or depot_location
            coords.append(loc)

        total_km = 0.0
        for p1, p2 in zip(coords[:-1], coords[1:]):
            total_km += haversine_distance_km(p1, p2)

        total_km = round(total_km, 4)
        dur_min = estimate_duration_minutes(
            distance_km=total_km,
            speed_kmh=self.optimizer.speed_kmh,
            service_time_per_stop_min=self.optimizer.service_time_per_stop_min,
            num_stops=len(stops),
        )
        return total_km, dur_min
