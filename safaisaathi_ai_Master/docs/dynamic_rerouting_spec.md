# Dynamic Re-routing: Specification & Architecture

Deterministic mid-shift route recalculation module for Person 4 of SafaiSaathi.
Code: `src/safaisaathi_ai/routing/`. Tests: `tests/test_dynamic_rerouting.py`.

## 1. Overview
The Dynamic Re-routing engine recalculates **only the remaining portion** of an active municipal waste collection route when operating conditions change mid-shift. Completed collection stops are strictly preserved in their original sequence and metrics. The engine re-optimizes remaining stops using Google OR-Tools and integrates directly with the Dynamic Priority Engine.

## 2. Supported Rerouting Triggers
- `ROAD_BLOCKED`: Graph edge transition unavailable (e.g. fallen tree, waterlogging, road repair).
- `VEHICLE_UNAVAILABLE`: Vehicle breakdown or maintenance requirement mid-route; automatically assigns feasible replacement vehicle if available.
- `CAPACITY_CHANGED`: Vehicle payload capacity reduced or constrained; prioritizes high-priority stops and defers lower-priority stops with transparent reasoning.
- `NEW_HIGH_PRIORITY_REQUEST`: Urgent on-demand citizen waste request or emergency collection site dynamically inserted into the active route.
- `STOP_UNAVAILABLE`: Bin or collection site inaccessible; removed from route and recorded in `skipped_stops`.
- `BIN_CRITICAL`: Bin fill level exceeds critical thresholds (>= 90%) requiring prioritized collection.
- `VEHICLE_DEVIATION`: Current vehicle position deviates significantly (> 500m) from scheduled path, triggering re-optimization from vehicle's actual location.

## 3. Architecture & Components
- **`DynamicRerouter`**: Main service orchestrator (`src/safaisaathi_ai/routing/rerouter.py`). Manages trigger detection, completed stop preservation, vehicle substitution, capacity check, and result assembly.
- **`ORToolsOptimizer`**: Deterministic Travelling Salesperson Problem (TSP) / Vehicle Routing Problem (VRP) solver using Google OR-Tools (`src/safaisaathi_ai/routing/optimizer.py`). Supports start/end nodes, capacity dimensions, blocked edge avoidance penalties, and priority-weighted disjunctions.
- **`distance.py`**: Pure Python Haversine distance, distance matrix builder with blocked-edge penalty masking, and duration estimator. No external map APIs or live GPS services required.
- **`models.py`**: Pydantic v2 data models: `RerouteTriggerType`, `RerouteTrigger`, `StopCandidate`, `RerouteInput`, `SkippedStopInfo`, `DynamicRerouteResult`.
- **`scenarios.py`**: Factory for 10 realistic mock evaluation scenarios.

## 4. Priority Engine Integration
When an urgent stop candidate is introduced without an explicit priority score, the `DynamicRerouter` invokes `safaisaathi_ai.priority.PriorityEngine.score_bin(...)` or `score_request(...)`. This deterministically evaluates fill level, waste class, location hazard, and waiting time to yield an authoritative 0–100 score and `PriorityLevel`.

## 5. Completed Stops Preservation
Stops already completed by the vehicle are immutable:
- They are never re-ordered or dropped.
- Their ETAs, locations, and cumulative payload loads are maintained.
- The new route begins at the current vehicle position (or last completed stop) and concludes at the depot facility.

## 6. Output Contract
Produces `safaisaathi_ai.contracts.outputs.DynamicRerouteResult`, optionally wrapped in `safaisaathi_ai.contracts.common.ResultEnvelope[DynamicRerouteResult]`.
- `reroute_id`: Unique deterministic run identifier.
- `triggered`: Boolean indicating if rerouting was triggered.
- `trigger_type`: Identifier of trigger(s) activated.
- `trigger_reason`: Descriptive explanation.
- `vehicle_id`: Active vehicle ID (original or replacement).
- `previous_route`: Route prior to disruption.
- `updated_route`: Re-optimized route (or None if unfeasible).
- `completed_stops`: Preserved completed stop list.
- `remaining_stops`: Newly sequenced remaining stops.
- `added_stops`: Urgent stops added.
- `skipped_stops`: List of deferred/inaccessible stops with explicit reasons.
- `total_distance`: Total route distance (km).
- `estimated_duration`: Total estimated duration (minutes).
- `capacity_used`: Running cumulative waste load (kg).
- `capacity_remaining`: Unused vehicle capacity (kg).
- `rerouted_at`: Timezone-aware timestamp.
- `warnings`: Operational notifications and telemetry logs.
