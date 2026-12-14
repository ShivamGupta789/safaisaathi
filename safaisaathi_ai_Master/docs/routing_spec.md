# Route Optimization (Step 4)

STATUS: implementation written, **not yet executed against OR-Tools** (see README/report).

Flow: local/mock data -> `RoutingRequest` -> `RouteOptimizer` (OR-Tools) -> `RouteOptimizationResult`.

## Input (`routing/models.py`)
- `RoutingRequest`: `depot`, `vehicles` (existing `Vehicle`), `stops`, `start_time` (explicit, tz-aware), `config`.
- `RoutingStop`: `stop_id`, `location` (`LatLng`), `demand_kg`, optional `service_time_min`.
  Build from existing contracts with `RoutingStop.from_bin(...)` / `from_request(...)`.
- `RoutingDepot`: `depot_id`, `location`; `RoutingDepot.from_facility(Facility)`.
- `RoutingConfig`: `average_speed_kmh` (25), `road_factor` (1.3), `default_service_time_min` (0),
  `max_route_duration_min` (None), `solver_time_limit_s` (10, safety net only).

## Model
- Every vehicle starts and ends at the depot; `Vehicle.location`, `shift_*`, `depot_id` are not used.
- Distance = haversine x `road_factor`, whole metres. Travel time = distance / `average_speed_kmh`, whole seconds.
- Capacity: pick-up load per vehicle <= `capacity_kg` (1 g resolution).
- Optional hard cap on route duration (travel + service, incl. return).
- Objective: minimise distance; stops are optional with a drop penalty above any route cost.
- Stops with demand above the largest vehicle are dropped before solving.
- Search: PATH_CHEAPEST_ARC + GREEDY_DESCENT (self-terminating, deterministic).

## Output (existing contract, unchanged)
- `Route.stops` lists collection stops only (depot excluded); `distance_km` / `duration_min` cover depot -> stops -> depot,
  duration includes service time. `RouteStop.eta` = arrival (before service); `load_after_kg` = cumulative pick-up.
- Vehicles with no stops are omitted from `routes`. `dropped_stop_ids` keeps input order.
- `total_distance_km` = sum of route `distance_km`.

## Mock data
`data/mock/routing_stops.json` (13 stops; `stop_099` is larger than every vehicle). Vehicles/depot come from
`vehicles.json` / `facilities.json` via `routing.load_mock_routing_request()`.
