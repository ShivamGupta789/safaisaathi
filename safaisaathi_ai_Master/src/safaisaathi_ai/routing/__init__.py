"""SafaiSaathi Routing Module.

Provides:
- Deterministic multi-vehicle route optimization using Google OR-Tools
- Dynamic point-to-point re-routing with disruption triggers and Priority Engine integration
"""
from safaisaathi_ai.routing.distance import (
    compute_distance_matrix,
    estimate_duration_minutes,
    haversine_distance_km,
    haversine_distance_meters,
)
from safaisaathi_ai.routing.geo import EARTH_RADIUS_KM, haversine_km
from safaisaathi_ai.routing.mock import (
    DEFAULT_MOCK_START_TIME,
    load_mock_routing_request,
    load_mock_stops,
)
from safaisaathi_ai.routing.models import (
    DynamicRerouteResult,
    Kg,
    MAX_KG,
    Minutes,
    RerouteInput,
    RerouteTrigger,
    RerouteTriggerType,
    Route,
    RouteStop,
    RoutingConfig,
    RoutingDepot,
    RoutingRequest,
    RoutingStop,
    SkippedStopInfo,
    StopCandidate,
)
from safaisaathi_ai.routing.optimizer import (
    OptimizationResult,
    ORToolsOptimizer,
    RouteOptimizer,
    build_matrices,
    optimize_routes,
)
from safaisaathi_ai.routing.rerouter import (
    DynamicRerouter,
)
from safaisaathi_ai.routing.scenarios import (
    scenario_alternative_vehicle_assignment,
    scenario_multiple_simultaneous_triggers,
    scenario_new_critical_bin,
    scenario_no_feasible_reroute,
    scenario_no_remaining_stops,
    scenario_road_blockage,
    scenario_stop_unavailable,
    scenario_vehicle_capacity_reduction,
    scenario_vehicle_deviation,
    scenario_vehicle_unavailable,
)

__all__ = [
    # Static OR-Tools Routing
    "DEFAULT_MOCK_START_TIME",
    "EARTH_RADIUS_KM",
    "Kg",
    "MAX_KG",
    "Minutes",
    "RouteOptimizer",
    "RoutingConfig",
    "RoutingDepot",
    "RoutingRequest",
    "RoutingStop",
    "build_matrices",
    "haversine_km",
    "load_mock_routing_request",
    "load_mock_stops",
    "optimize_routes",
    # Dynamic Re-routing & Distance
    "compute_distance_matrix",
    "estimate_duration_minutes",
    "haversine_distance_km",
    "haversine_distance_meters",
    "ORToolsOptimizer",
    "OptimizationResult",
    "DynamicRerouteResult",
    "RerouteInput",
    "RerouteTrigger",
    "RerouteTriggerType",
    "Route",
    "RouteStop",
    "SkippedStopInfo",
    "StopCandidate",
    "DynamicRerouter",
    # Scenarios
    "scenario_alternative_vehicle_assignment",
    "scenario_multiple_simultaneous_triggers",
    "scenario_new_critical_bin",
    "scenario_no_feasible_reroute",
    "scenario_no_remaining_stops",
    "scenario_road_blockage",
    "scenario_stop_unavailable",
    "scenario_vehicle_capacity_reduction",
    "scenario_vehicle_deviation",
    "scenario_vehicle_unavailable",
]
