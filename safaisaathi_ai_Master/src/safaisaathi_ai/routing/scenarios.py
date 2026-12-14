"""Realistic mock scenarios for SafaiSaathi Dynamic Re-routing.

Provides factory functions for all 10 standard evaluation scenarios:
1. Road blockage
2. New critical bin
3. Vehicle capacity reduction
4. Vehicle unavailable
5. Alternative vehicle assignment
6. Stop unavailable
7. Multiple simultaneous triggers
8. No feasible reroute
9. Vehicle deviation
10. No remaining stops
"""
from __future__ import annotations

from datetime import datetime, timezone

from safaisaathi_ai.contracts.common import LatLng, PriorityLevel, WasteClass
from safaisaathi_ai.contracts.entities import Vehicle
from safaisaathi_ai.contracts.outputs import Route, RouteStop
from safaisaathi_ai.routing.models import (
    RerouteInput,
    RerouteTrigger,
    RerouteTriggerType,
    StopCandidate,
)

DEFAULT_TIMESTAMP = datetime(2025, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
DEPOT_LOC = LatLng(lat=20.0000, lng=77.0000)

# Predefined locations for realistic city coordinates
LOC_BIN_1 = LatLng(lat=20.0020, lng=77.0030)
LOC_BIN_2 = LatLng(lat=20.0050, lng=77.0080)
LOC_BIN_3 = LatLng(lat=20.0090, lng=77.0120)
LOC_BIN_4 = LatLng(lat=20.0150, lng=77.0180)
LOC_URGENT = LatLng(lat=20.0060, lng=77.0100)


def _base_vehicle(
    vehicle_id: str = "veh_001",
    capacity_kg: float = 1000.0,
    status: str = "on_route",
) -> Vehicle:
    return Vehicle(
        vehicle_id=vehicle_id,
        capacity_kg=capacity_kg,
        type="compactor",
        status=status,
        location=DEPOT_LOC,
    )


def _base_route(vehicle_id: str = "veh_001") -> Route:
    return Route(
        vehicle_id=vehicle_id,
        stops=[
            RouteStop(stop_id="bin_01", location=LOC_BIN_1, load_after_kg=100.0),
            RouteStop(stop_id="bin_02", location=LOC_BIN_2, load_after_kg=200.0),
            RouteStop(stop_id="bin_03", location=LOC_BIN_3, load_after_kg=300.0),
            RouteStop(stop_id="bin_04", location=LOC_BIN_4, load_after_kg=400.0),
        ],
        distance_km=8.5,
        duration_min=45.0,
    )


def scenario_road_blockage() -> RerouteInput:
    """Scenario 1: Road blockage between bin_02 and bin_03."""
    route = _base_route()
    completed = [route.stops[0]]  # bin_01 completed
    return RerouteInput(
        current_route=route,
        vehicle=_base_vehicle(),
        completed_stops=completed,
        blocked_edges=[("bin_02", "bin_03")],
        stop_demands={"bin_02": 100.0, "bin_03": 100.0, "bin_04": 100.0},
        stop_priorities={"bin_02": 60.0, "bin_03": 65.0, "bin_04": 70.0},
        stop_locations={"bin_02": LOC_BIN_2, "bin_03": LOC_BIN_3, "bin_04": LOC_BIN_4},
        as_of=DEFAULT_TIMESTAMP,
    )


def scenario_new_critical_bin() -> RerouteInput:
    """Scenario 2: A critical bin appears mid-route with 95% fill."""
    route = _base_route()
    completed = [route.stops[0]]
    urgent_bin = StopCandidate(
        stop_id="bin_urgent_99",
        location=LOC_URGENT,
        demand_kg=150.0,
        priority_score=92.0,
        priority_level=PriorityLevel.CRITICAL,
        waste_type=WasteClass.MIXED,
        fill_pct=95.0,
    )
    return RerouteInput(
        current_route=route,
        vehicle=_base_vehicle(),
        completed_stops=completed,
        new_urgent_stops=[urgent_bin],
        stop_demands={"bin_02": 100.0, "bin_03": 100.0, "bin_04": 100.0},
        stop_priorities={"bin_02": 50.0, "bin_03": 55.0, "bin_04": 60.0},
        stop_locations={"bin_02": LOC_BIN_2, "bin_03": LOC_BIN_3, "bin_04": LOC_BIN_4},
        as_of=DEFAULT_TIMESTAMP,
    )


def scenario_vehicle_capacity_reduction() -> RerouteInput:
    """Scenario 3: Remaining vehicle capacity drops, unable to collect all remaining."""
    route = _base_route()
    completed = [route.stops[0]]  # 100 kg completed
    # Remaining bins need 300 kg total, but remaining capacity is reduced to 150 kg
    return RerouteInput(
        current_route=route,
        vehicle=_base_vehicle(capacity_kg=1000.0),
        completed_stops=completed,
        vehicle_remaining_capacity=150.0,
        stop_demands={"bin_02": 100.0, "bin_03": 100.0, "bin_04": 100.0},
        stop_priorities={"bin_02": 95.0, "bin_03": 85.0, "bin_04": 40.0},
        stop_locations={"bin_02": LOC_BIN_2, "bin_03": LOC_BIN_3, "bin_04": LOC_BIN_4},
        as_of=DEFAULT_TIMESTAMP,
    )


def scenario_vehicle_unavailable() -> RerouteInput:
    """Scenario 4: Current vehicle breaks down, no alternative available."""
    route = _base_route()
    down_vehicle = _base_vehicle(status="breakdown")
    completed = [route.stops[0]]
    return RerouteInput(
        current_route=route,
        vehicle=down_vehicle,
        completed_stops=completed,
        available_vehicles=[],  # No spare vehicle
        stop_demands={"bin_02": 100.0, "bin_03": 100.0, "bin_04": 100.0},
        stop_locations={"bin_02": LOC_BIN_2, "bin_03": LOC_BIN_3, "bin_04": LOC_BIN_4},
        triggers=[
            RerouteTrigger(
                trigger_type=RerouteTriggerType.VEHICLE_UNAVAILABLE,
                reason="Engine breakdown on field",
                as_of=DEFAULT_TIMESTAMP,
            )
        ],
        as_of=DEFAULT_TIMESTAMP,
    )


def scenario_alternative_vehicle_assignment() -> RerouteInput:
    """Scenario 5: Current vehicle breakdown, reassigned to available backup vehicle."""
    route = _base_route()
    down_vehicle = _base_vehicle(status="breakdown")
    backup_vehicle = Vehicle(
        vehicle_id="veh_backup_2",
        capacity_kg=1500.0,
        type="tipper",
        status="available",
        location=DEPOT_LOC,
    )
    completed = [route.stops[0]]
    return RerouteInput(
        current_route=route,
        vehicle=down_vehicle,
        completed_stops=completed,
        available_vehicles=[backup_vehicle],
        stop_demands={"bin_02": 100.0, "bin_03": 100.0, "bin_04": 100.0},
        stop_priorities={"bin_02": 60.0, "bin_03": 70.0, "bin_04": 80.0},
        stop_locations={"bin_02": LOC_BIN_2, "bin_03": LOC_BIN_3, "bin_04": LOC_BIN_4},
        triggers=[
            RerouteTrigger(
                trigger_type=RerouteTriggerType.VEHICLE_UNAVAILABLE,
                reason="Mechanical failure on veh_001",
                as_of=DEFAULT_TIMESTAMP,
            )
        ],
        as_of=DEFAULT_TIMESTAMP,
    )


def scenario_stop_unavailable() -> RerouteInput:
    """Scenario 6: bin_02 is blocked by construction and cannot be serviced."""
    route = _base_route()
    completed = [route.stops[0]]
    return RerouteInput(
        current_route=route,
        vehicle=_base_vehicle(),
        completed_stops=completed,
        unavailable_stops=["bin_02"],
        stop_demands={"bin_02": 100.0, "bin_03": 100.0, "bin_04": 100.0},
        stop_locations={"bin_02": LOC_BIN_2, "bin_03": LOC_BIN_3, "bin_04": LOC_BIN_4},
        as_of=DEFAULT_TIMESTAMP,
    )


def scenario_multiple_simultaneous_triggers() -> RerouteInput:
    """Scenario 7: Both a road blockage and a new urgent stop occur."""
    route = _base_route()
    completed = [route.stops[0]]
    urgent_bin = StopCandidate(
        stop_id="bin_urgent_99",
        location=LOC_URGENT,
        demand_kg=120.0,
        priority_score=90.0,
        priority_level=PriorityLevel.CRITICAL,
    )
    return RerouteInput(
        current_route=route,
        vehicle=_base_vehicle(),
        completed_stops=completed,
        blocked_edges=[("bin_02", "bin_03")],
        new_urgent_stops=[urgent_bin],
        stop_demands={"bin_02": 100.0, "bin_03": 100.0, "bin_04": 100.0},
        stop_priorities={"bin_02": 60.0, "bin_03": 70.0, "bin_04": 80.0},
        stop_locations={"bin_02": LOC_BIN_2, "bin_03": LOC_BIN_3, "bin_04": LOC_BIN_4},
        as_of=DEFAULT_TIMESTAMP,
    )


def scenario_no_feasible_reroute() -> RerouteInput:
    """Scenario 8: All edges to remaining stops are blocked."""
    route = _base_route()
    completed = [route.stops[0]]
    # Block edges to and from bin_02, bin_03, bin_04
    all_blocked = [
        ("bin_01", "bin_02"),
        ("bin_01", "bin_03"),
        ("bin_01", "bin_04"),
        ("vehicle_pos", "bin_02"),
        ("vehicle_pos", "bin_03"),
        ("vehicle_pos", "bin_04"),
        ("depot", "bin_02"),
        ("depot", "bin_03"),
        ("depot", "bin_04"),
        ("bin_02", "depot"),
        ("bin_03", "depot"),
        ("bin_04", "depot"),
    ]
    return RerouteInput(
        current_route=route,
        vehicle=_base_vehicle(),
        completed_stops=completed,
        blocked_edges=all_blocked,
        stop_demands={"bin_02": 100.0, "bin_03": 100.0, "bin_04": 100.0},
        stop_locations={"bin_02": LOC_BIN_2, "bin_03": LOC_BIN_3, "bin_04": LOC_BIN_4},
        as_of=DEFAULT_TIMESTAMP,
    )


def scenario_vehicle_deviation() -> RerouteInput:
    """Scenario 9: Vehicle position is 1.5 km away from expected route."""
    route = _base_route()
    completed = [route.stops[0]]
    deviated_loc = LatLng(lat=20.0300, lng=77.0350)
    return RerouteInput(
        current_route=route,
        vehicle=_base_vehicle(),
        completed_stops=completed,
        current_vehicle_location=deviated_loc,
        deviation_threshold_meters=500.0,
        stop_demands={"bin_02": 100.0, "bin_03": 100.0, "bin_04": 100.0},
        stop_locations={"bin_02": LOC_BIN_2, "bin_03": LOC_BIN_3, "bin_04": LOC_BIN_4},
        as_of=DEFAULT_TIMESTAMP,
    )


def scenario_no_remaining_stops() -> RerouteInput:
    """Scenario 10: All stops on the route were already completed."""
    route = _base_route()
    # All 4 stops completed
    return RerouteInput(
        current_route=route,
        vehicle=_base_vehicle(),
        completed_stops=list(route.stops),
        remaining_stops=[],
        stop_demands={},
        as_of=DEFAULT_TIMESTAMP,
    )
