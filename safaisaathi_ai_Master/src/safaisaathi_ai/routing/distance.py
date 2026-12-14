"""Geographic and distance utility functions for SafaiSaathi routing.

Pure Python, deterministic calculations based on the Haversine formula.
No external GPS or map APIs required.
"""
from __future__ import annotations

import math
from typing import Sequence

from safaisaathi_ai.contracts.common import LatLng

EARTH_RADIUS_KM = 6371.0088
DEFAULT_VEHICLE_SPEED_KMH = 25.0
DEFAULT_SERVICE_TIME_PER_STOP_MIN = 5.0
BLOCKED_EDGE_PENALTY_METERS = 10_000_000  # 10,000 km in meters


def _extract_coords(point: LatLng | tuple[float, float] | dict) -> tuple[float, float]:
    if isinstance(point, LatLng):
        return point.lat, point.lng
    if isinstance(point, (tuple, list)) and len(point) >= 2:
        return float(point[0]), float(point[1])
    if isinstance(point, dict) and "lat" in point and "lng" in point:
        return float(point["lat"]), float(point["lng"])
    raise TypeError(f"Unsupported coordinate format: {type(point).__name__}")


def haversine_distance_km(
    p1: LatLng | tuple[float, float] | dict,
    p2: LatLng | tuple[float, float] | dict,
) -> float:
    """Calculate the great-circle distance between two points in kilometers."""
    lat1, lng1 = _extract_coords(p1)
    lat2, lng2 = _extract_coords(p2)

    if lat1 == lat2 and lng1 == lng2:
        return 0.0

    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lng2 - lng1)

    a = (
        math.sin(delta_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2.0) ** 2
    )
    # Clamp to avoid floating point precision issues outside [-1, 1]
    a = min(1.0, max(0.0, a))
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return round(EARTH_RADIUS_KM * c, 4)


def haversine_distance_meters(
    p1: LatLng | tuple[float, float] | dict,
    p2: LatLng | tuple[float, float] | dict,
) -> float:
    """Calculate the great-circle distance between two points in meters."""
    return round(haversine_distance_km(p1, p2) * 1000.0, 1)


def estimate_duration_minutes(
    distance_km: float,
    speed_kmh: float = DEFAULT_VEHICLE_SPEED_KMH,
    service_time_per_stop_min: float = DEFAULT_SERVICE_TIME_PER_STOP_MIN,
    num_stops: int = 0,
) -> float:
    """Estimate total duration in minutes including travel time and stop service time."""
    if speed_kmh <= 0:
        raise ValueError("speed_kmh must be positive")
    travel_time = (distance_km / speed_kmh) * 60.0
    total_service = max(0, num_stops) * service_time_per_stop_min
    return round(travel_time + total_service, 2)


def compute_distance_matrix(
    locations: Sequence[LatLng | tuple[float, float]],
    node_ids: Sequence[str] | None = None,
    blocked_edges: set[tuple[str, str]] | None = None,
    block_penalty_meters: int = BLOCKED_EDGE_PENALTY_METERS,
) -> list[list[int]]:
    """Compute an integer distance matrix in meters for OR-Tools.

    If an edge (u, v) or (v, u) is in `blocked_edges`, its distance is set to
    `block_penalty_meters` to prevent the solver from routing through it.
    """
    n = len(locations)
    matrix: list[list[int]] = [[0] * n for _ in range(n)]
    norm_blocked = set()
    if blocked_edges and node_ids:
        for u, v in blocked_edges:
            norm_blocked.add((str(u).strip(), str(v).strip()))
            norm_blocked.add((str(v).strip(), str(u).strip()))

    for i in range(n):
        for j in range(n):
            if i == j:
                matrix[i][j] = 0
                continue
            is_blocked = False
            if norm_blocked and node_ids:
                u_id = str(node_ids[i]).strip()
                v_id = str(node_ids[j]).strip()
                if (u_id, v_id) in norm_blocked:
                    is_blocked = True

            if is_blocked:
                matrix[i][j] = block_penalty_meters
            else:
                dist_m = int(round(haversine_distance_meters(locations[i], locations[j])))
                matrix[i][j] = dist_m

    return matrix
