"""Route Optimization and OR-Tools Solvers for SafaiSaathi.

Provides:
1. Multi-vehicle capacitated route optimization:
   `RouteOptimizer`, `optimize_routes`, `build_matrices`
2. Dynamic point-to-point / disjunction-based route optimizer:
   `ORToolsOptimizer`, `OptimizationResult`
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import math
from typing import Sequence

from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from safaisaathi_ai.contracts import Route, RouteOptimizationResult, RouteStop
from safaisaathi_ai.contracts.common import LatLng
from safaisaathi_ai.routing.distance import (
    BLOCKED_EDGE_PENALTY_METERS,
    compute_distance_matrix,
    estimate_duration_minutes,
    haversine_distance_km,
)
from safaisaathi_ai.routing.geo import haversine_km
from safaisaathi_ai.routing.models import RoutingRequest, StopCandidate

# ---------------------------------------------------------------------------
# 1. Multi-vehicle RouteOptimizer (Static / Batch CVRP)
# ---------------------------------------------------------------------------

_INT64_SAFE = 4 * 10**18
_MAX_WEIGHT_KG = 10_000  # cap on the demand part of a drop penalty


def _round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5))


def _grams(kg: float) -> int:
    return _round_half_up(kg * 1000.0)


def build_matrices(locations, road_factor: float, speed_kmh: float):
    """Return (distance_m, travel_s) as integer matrices for `locations` (LatLng list)."""
    n = len(locations)
    dist = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            km = haversine_km(locations[i].lat, locations[i].lng,
                              locations[j].lat, locations[j].lng) * road_factor
            dist[i][j] = dist[j][i] = _round_half_up(km * 1000.0)
    speed_mps = speed_kmh / 3.6
    travel = [[_round_half_up(dist[i][j] / speed_mps) for j in range(n)] for i in range(n)]
    return dist, travel


def _solve(dist, travel, service_s, demands_g, capacities_g, max_duration_s,
           penalties, time_limit_s):
    """Run OR-Tools. Returns one list of stop node indices (depot excluded) per vehicle."""
    n_nodes, n_veh = len(dist), len(capacities_g)
    manager = pywrapcp.RoutingIndexManager(n_nodes, n_veh, 0)
    routing = pywrapcp.RoutingModel(manager)

    def distance_cb(from_index, to_index):
        return dist[manager.IndexToNode(from_index)][manager.IndexToNode(to_index)]

    routing.SetArcCostEvaluatorOfAllVehicles(routing.RegisterTransitCallback(distance_cb))

    def demand_cb(from_index):
        return demands_g[manager.IndexToNode(from_index)]

    routing.AddDimensionWithVehicleCapacity(
        routing.RegisterUnaryTransitCallback(demand_cb), 0, capacities_g, True, "Capacity")

    if max_duration_s is not None:
        def time_cb(from_index, to_index):
            f, t = manager.IndexToNode(from_index), manager.IndexToNode(to_index)
            return travel[f][t] + service_s[f]

        routing.AddDimension(routing.RegisterTransitCallback(time_cb), 0,
                             max_duration_s, True, "Time")

    for node in range(1, n_nodes):
        routing.AddDisjunction([manager.NodeToIndex(node)], penalties[node])

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GREEDY_DESCENT
    params.time_limit.seconds = time_limit_s

    solution = routing.SolveWithParameters(params)
    if solution is None:  # cannot normally happen: all stops are optional
        raise RuntimeError(f"OR-Tools returned no solution (status={routing.status()})")

    sequences = []
    for v in range(n_veh):
        index, seq = routing.Start(v), []
        while not routing.IsEnd(index):
            node = manager.IndexToNode(index)
            if node != 0:
                seq.append(node)
            index = solution.Value(routing.NextVar(index))
        sequences.append(seq)
    return sequences


class RouteOptimizer:
    """Stateless; `optimize` is a pure function of its request."""

    def optimize(self, request) -> RouteOptimizationResult:
        if isinstance(request, dict):
            request = RoutingRequest.model_validate(request)
        elif not isinstance(request, RoutingRequest):
            raise TypeError("request must be a RoutingRequest (or a dict that validates as one)")

        cfg, stops, vehicles = request.config, request.stops, request.vehicles
        if not stops:
            return RouteOptimizationResult(routes=[], dropped_stop_ids=[], total_distance_km=0.0)

        capacities_g = [_grams(v.capacity_kg) for v in vehicles]
        max_cap_g = max(capacities_g)
        eligible = [s for s in stops if _grams(s.demand_kg) <= max_cap_g]
        if not eligible:
            return RouteOptimizationResult(
                routes=[], dropped_stop_ids=[s.stop_id for s in stops], total_distance_km=0.0)

        # node 0 = depot, node k = eligible[k-1]
        locations = [request.depot.location] + [s.location for s in eligible]
        dist, travel = build_matrices(locations, cfg.road_factor, cfg.average_speed_kmh)

        def svc_min(s):
            return cfg.default_service_time_min if s.service_time_min is None else s.service_time_min

        service_s = [0] + [_round_half_up(svc_min(s) * 60.0) for s in eligible]
        demands_g = [0] + [_grams(s.demand_kg) for s in eligible]

        # Drop penalty > any route cost, so serving beats dropping; weight protects heavy stops.
        n_nodes = len(locations)
        route_cost_bound = max(max(row) for row in dist) * n_nodes + 1
        penalties = [0] + [
            route_cost_bound * (1 + min(math.ceil(d / 1000), _MAX_WEIGHT_KG)) for d in demands_g[1:]
        ]
        if sum(penalties) > _INT64_SAFE:
            raise ValueError("routing problem is too large or too spread out for the solver")

        max_duration_s = (None if cfg.max_route_duration_min is None
                          else _round_half_up(cfg.max_route_duration_min * 60.0))

        sequences = _solve(dist, travel, service_s, demands_g, capacities_g, max_duration_s,
                           penalties, cfg.solver_time_limit_s)

        routes, served = [], set()
        for vehicle, seq in zip(vehicles, sequences):
            if not seq:
                continue  # vehicles with nothing to do are omitted
            route_stops, load_g, t_s, dist_m = [], 0, 0, 0
            prev = 0
            for node in seq:
                dist_m += dist[prev][node]
                t_s += (service_s[prev] + travel[prev][node])
                load_g += demands_g[node]
                stop = eligible[node - 1]
                route_stops.append(RouteStop(
                    stop_id=stop.stop_id,
                    eta=request.start_time + timedelta(seconds=t_s),  # arrival, before service
                    load_after_kg=round(load_g / 1000.0, 3),
                    location=stop.location,
                ))
                served.add(stop.stop_id)
                prev = node
            dist_m += dist[prev][0]
            t_s += service_s[prev] + travel[prev][0]  # service at last stop + drive home
            routes.append(Route(
                vehicle_id=vehicle.vehicle_id,
                stops=route_stops,
                distance_km=round(dist_m / 1000.0, 3),
                duration_min=round(t_s / 60.0, 2),
            ))

        return RouteOptimizationResult(
            routes=routes,
            dropped_stop_ids=[s.stop_id for s in stops if s.stop_id not in served],
            total_distance_km=round(sum(r.distance_km for r in routes), 3),
        )


def optimize_routes(request) -> RouteOptimizationResult:
    """Convenience wrapper around `RouteOptimizer().optimize(request)`."""
    return RouteOptimizer().optimize(request)


# ---------------------------------------------------------------------------
# 2. ORToolsOptimizer for Dynamic Re-routing
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OptimizationResult:
    """Result of an OR-Tools route optimization run."""

    ordered_stops: list[StopCandidate]
    distance_km: float
    duration_min: float
    dropped_stops: list[tuple[StopCandidate, str]]  # (stop, reason)


class ORToolsOptimizer:
    """Deterministic OR-Tools route optimizer for dynamic re-routing."""

    def __init__(
        self,
        time_limit_seconds: int = 1,
        speed_kmh: float = 25.0,
        service_time_per_stop_min: float = 5.0,
    ) -> None:
        self.time_limit_seconds = time_limit_seconds
        self.speed_kmh = speed_kmh
        self.service_time_per_stop_min = service_time_per_stop_min

    def optimize(
        self,
        start_location: LatLng,
        end_location: LatLng,
        candidate_stops: Sequence[StopCandidate],
        vehicle_capacity_kg: float,
        blocked_edges: Sequence[tuple[str, str]] | set[tuple[str, str]] | None = None,
        start_node_id: str = "start",
        end_node_id: str = "depot",
    ) -> OptimizationResult:
        """Find the optimal route visiting candidate stops from start to end.

        Respects capacity limits, prioritizes higher-priority stops when capacity is
        exceeded, and avoids transitions specified in `blocked_edges`.
        """
        stops_list = list(candidate_stops)

        # Edge case: No stops to visit
        if not stops_list:
            direct_dist = haversine_distance_km(start_location, end_location)
            duration = estimate_duration_minutes(
                direct_dist, self.speed_kmh, self.service_time_per_stop_min, num_stops=0
            )
            return OptimizationResult(
                ordered_stops=[],
                distance_km=direct_dist,
                duration_min=duration,
                dropped_stops=[],
            )

        # Normalize blocked edges
        norm_blocked: set[tuple[str, str]] = set()
        if blocked_edges:
            for u, v in blocked_edges:
                u_str, v_str = str(u).strip(), str(v).strip()
                norm_blocked.add((u_str, v_str))
                norm_blocked.add((v_str, u_str))

        # Check if direct start->end is blocked and there are no valid intermediate paths
        # Build node mapping:
        # Index 0: start
        # Index 1..N: stops
        # Index N+1: end
        n_stops = len(stops_list)
        node_ids = [start_node_id] + [s.stop_id for s in stops_list] + [end_node_id]
        locations = [start_location] + [s.location for s in stops_list] + [end_location]
        total_nodes = len(node_ids)

        start_idx = 0
        end_idx = total_nodes - 1

        dist_matrix = compute_distance_matrix(
            locations=locations,
            node_ids=node_ids,
            blocked_edges=norm_blocked,
            block_penalty_meters=BLOCKED_EDGE_PENALTY_METERS,
        )

        manager = pywrapcp.RoutingIndexManager(
            total_nodes,
            1,  # 1 vehicle
            [start_idx],
            [end_idx],
        )
        routing = pywrapcp.RoutingModel(manager)

        # Transit cost callback (distance in meters)
        def distance_callback(from_idx: int, to_idx: int) -> int:
            from_node = manager.IndexToNode(from_idx)
            to_node = manager.IndexToNode(to_idx)
            return dist_matrix[from_node][to_node]

        transit_cb_idx = routing.RegisterTransitCallback(distance_callback)
        routing.SetArcCostEvaluatorOfAllVehicles(transit_cb_idx)

        # Demand callback (kg)
        demands = [0] + [int(round(s.demand_kg)) for s in stops_list] + [0]

        def demand_callback(from_idx: int) -> int:
            from_node = manager.IndexToNode(from_idx)
            return demands[from_node]

        demand_cb_idx = routing.RegisterUnaryTransitCallback(demand_callback)
        routing.AddDimensionWithVehicleCapacity(
            demand_cb_idx,
            0,  # null capacity slack
            [int(round(vehicle_capacity_kg))],
            True,  # start cumul to zero
            "Capacity",
        )

        # Disjunctions for candidate stops:
        # Base penalty + priority weight * factor
        # Stops with higher priority have higher drop penalty.
        # Max penalty is ~ 1,200,000, which is much lower than BLOCKED_EDGE_PENALTY_METERS (10,000,000),
        # so OR-Tools will never cross a blocked edge to avoid dropping a stop.
        for i, stop in enumerate(stops_list, start=1):
            p_score = stop.priority_score if stop.priority_score is not None else 50.0
            penalty = int(100_000 + p_score * 10_000)
            routing.AddDisjunction([manager.NodeToIndex(i)], penalty)

        # Search parameters
        search_parameters = pywrapcp.DefaultRoutingSearchParameters()
        search_parameters.first_solution_strategy = (
            routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
        )
        search_parameters.local_search_metaheuristic = (
            routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
        )
        search_parameters.time_limit.seconds = self.time_limit_seconds
        search_parameters.log_search = False

        solution = routing.SolveWithParameters(search_parameters)

        if not solution:
            # Fallback if no feasible solution at all
            dropped = [(s, "No feasible route found by optimizer") for s in stops_list]
            direct_dist = haversine_distance_km(start_location, end_location)
            duration = estimate_duration_minutes(
                direct_dist, self.speed_kmh, self.service_time_per_stop_min, num_stops=0
            )
            return OptimizationResult(
                ordered_stops=[],
                distance_km=direct_dist,
                duration_min=duration,
                dropped_stops=dropped,
            )

        # Extract visited nodes
        visited_nodes: list[int] = []
        curr_idx = routing.Start(0)
        while not routing.IsEnd(curr_idx):
            node = manager.IndexToNode(curr_idx)
            visited_nodes.append(node)
            curr_idx = solution.Value(routing.NextVar(curr_idx))
        visited_nodes.append(manager.IndexToNode(curr_idx))

        # Check for blocked edge usage in the solution
        has_blocked_edge = False
        for a, b in zip(visited_nodes[:-1], visited_nodes[1:]):
            if dist_matrix[a][b] >= BLOCKED_EDGE_PENALTY_METERS // 2:
                has_blocked_edge = True
                break

        visited_stop_indices = set(visited_nodes[1:-1])
        ordered_stops: list[StopCandidate] = []
        dropped_stops: list[tuple[StopCandidate, str]] = []

        for i, stop in enumerate(stops_list, start=1):
            if i in visited_stop_indices and not has_blocked_edge:
                pass
            else:
                reason = "Dropped by optimizer due to capacity or road blockage"
                if (stop.stop_id, end_node_id) in norm_blocked or (start_node_id, stop.stop_id) in norm_blocked:
                    reason = "Unreachable due to road blockage"
                elif stop.demand_kg > vehicle_capacity_kg:
                    reason = f"Demand ({stop.demand_kg} kg) exceeds vehicle capacity ({vehicle_capacity_kg} kg)"
                dropped_stops.append((stop, reason))

        if not has_blocked_edge:
            for node in visited_nodes[1:-1]:
                stop_idx = node - 1
                ordered_stops.append(stops_list[stop_idx])

        # Calculate actual path distance
        path_coords = [locations[n] for n in visited_nodes] if not has_blocked_edge else [locations[0], locations[-1]]
        actual_dist_km = 0.0
        for p1, p2 in zip(path_coords[:-1], path_coords[1:]):
            actual_dist_km += haversine_distance_km(p1, p2)

        actual_dist_km = round(actual_dist_km, 4)
        duration = estimate_duration_minutes(
            actual_dist_km,
            self.speed_kmh,
            self.service_time_per_stop_min,
            num_stops=len(ordered_stops),
        )

        return OptimizationResult(
            ordered_stops=ordered_stops,
            distance_km=actual_dist_km,
            duration_min=duration,
            dropped_stops=dropped_stops,
        )


__all__ = [
    "ORToolsOptimizer",
    "OptimizationResult",
    "RouteOptimizer",
    "build_matrices",
    "optimize_routes",
]
