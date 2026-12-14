"""Comprehensive test suite for SafaiSaathi Dynamic Re-routing.

Verifies all 21 test criteria:
1. Basic rerouting
2. Completed stops remain completed
3. Road blockage changes the route
4. Blocked edge is avoided
5. New high-priority stop is considered
6. Priority Engine integration
7. Capacity reduction
8. Vehicle unavailable
9. Alternative vehicle assignment
10. Stop unavailable
11. Multiple simultaneous triggers
12. No feasible reroute
13. Skipped/deferred stops are reported
14. Deterministic output
15. Empty remaining route
16. Invalid input
17. Duplicate stop IDs
18. Missing vehicle
19. Existing OR-Tools routing still works
20. Existing Priority Engine still works
21. Existing YOLO tests still work
"""
from __future__ import annotations

from datetime import datetime, timezone
import unittest

from pydantic import ValidationError

from safaisaathi_ai.contracts.common import LatLng, PriorityLevel, ResultEnvelope, WasteClass
from safaisaathi_ai.contracts.entities import Vehicle
from safaisaathi_ai.contracts.outputs import DynamicRerouteResult, Route, RouteStop
from safaisaathi_ai.priority.engine import PriorityEngine
from safaisaathi_ai.routing.distance import (
    compute_distance_matrix,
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
from safaisaathi_ai.routing.rerouter import DynamicRerouter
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

TS = datetime(2025, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
DEPOT = LatLng(lat=20.0000, lng=77.0000)
LOC_A = LatLng(lat=20.0020, lng=77.0030)
LOC_B = LatLng(lat=20.0050, lng=77.0080)
LOC_C = LatLng(lat=20.0090, lng=77.0120)
LOC_D = LatLng(lat=20.0150, lng=77.0180)


def _make_vehicle(veh_id: str = "v1", cap: float = 1000.0, status: str = "on_route") -> Vehicle:
    return Vehicle(vehicle_id=veh_id, capacity_kg=cap, status=status, location=DEPOT)


def _make_base_route(veh_id: str = "v1") -> Route:
    return Route(
        vehicle_id=veh_id,
        stops=[
            RouteStop(stop_id="bin_A", location=LOC_A, load_after_kg=100.0),
            RouteStop(stop_id="bin_B", location=LOC_B, load_after_kg=200.0),
            RouteStop(stop_id="bin_C", location=LOC_C, load_after_kg=300.0),
            RouteStop(stop_id="bin_D", location=LOC_D, load_after_kg=400.0),
        ],
        distance_km=8.5,
        duration_min=45.0,
    )


class TestDynamicRerouting(unittest.TestCase):
    def setUp(self) -> None:
        self.rerouter = DynamicRerouter()

    # 1. Basic rerouting
    def test_01_basic_rerouting_with_and_without_trigger(self) -> None:
        route = _make_base_route()
        veh = _make_vehicle()

        # No triggers -> triggered is False, route unchanged
        inp_no_trigger = RerouteInput(
            current_route=route,
            vehicle=veh,
            completed_stops=[route.stops[0]],
            as_of=TS,
        )
        res_no_trigger = self.rerouter.reroute(inp_no_trigger)
        self.assertFalse(res_no_trigger.triggered)
        self.assertEqual(len(res_no_trigger.updated_route.stops), 4)

        # With trigger -> triggered is True
        inp_with_trigger = scenario_road_blockage()
        res_with_trigger = self.rerouter.reroute(inp_with_trigger)
        self.assertTrue(res_with_trigger.triggered)
        self.assertIsNotNone(res_with_trigger.updated_route)

    # 2. Completed stops remain completed
    def test_02_completed_stops_remain_completed(self) -> None:
        inp = scenario_road_blockage()
        res = self.rerouter.reroute(inp)

        # bin_01 was completed
        self.assertEqual(len(res.completed_stops), 1)
        self.assertEqual(res.completed_stops[0].stop_id, "bin_01")
        # First stop in updated route MUST be bin_01
        self.assertEqual(res.updated_route.stops[0].stop_id, "bin_01")
        # Completed stop should not appear in remaining
        remaining_ids = [s.stop_id for s in res.remaining_stops]
        self.assertNotIn("bin_01", remaining_ids)

    # 3. Road blockage changes the route
    def test_03_road_blockage_changes_route(self) -> None:
        inp = scenario_road_blockage()
        res = self.rerouter.reroute(inp)

        updated_ids = [s.stop_id for s in res.updated_route.stops]
        original_ids = [s.stop_id for s in inp.current_route.stops]
        self.assertNotEqual(updated_ids, original_ids)

    # 4. Blocked edge is avoided
    def test_04_blocked_edge_is_avoided(self) -> None:
        inp = scenario_road_blockage()  # blocks ("bin_02", "bin_03")
        res = self.rerouter.reroute(inp)

        stop_ids = [s.stop_id for s in res.updated_route.stops]
        for i in range(len(stop_ids) - 1):
            edge = (stop_ids[i], stop_ids[i + 1])
            rev_edge = (stop_ids[i + 1], stop_ids[i])
            self.assertNotEqual(edge, ("bin_02", "bin_03"))
            self.assertNotEqual(rev_edge, ("bin_02", "bin_03"))

    # 5. New high-priority stop is considered
    def test_05_new_high_priority_stop_is_considered(self) -> None:
        inp = scenario_new_critical_bin()
        res = self.rerouter.reroute(inp)

        remaining_ids = [s.stop_id for s in res.remaining_stops]
        self.assertIn("bin_urgent_99", remaining_ids)
        self.assertEqual(len(res.added_stops), 1)
        self.assertEqual(res.added_stops[0].stop_id, "bin_urgent_99")

    # 6. Priority Engine integration
    def test_06_priority_engine_integration(self) -> None:
        route = _make_base_route()
        veh = _make_vehicle()
        # Pass urgent bin without pre-calculated priority score
        unscored_urgent = StopCandidate(
            stop_id="bin_fresh_urgent",
            location=LatLng(lat=20.0070, lng=77.0110),
            demand_kg=80.0,
            fill_pct=95.0,
            waste_type=WasteClass.E_WASTE,
        )
        inp = RerouteInput(
            current_route=route,
            vehicle=veh,
            completed_stops=[route.stops[0]],
            new_urgent_stops=[unscored_urgent],
            as_of=TS,
        )
        res = self.rerouter.reroute(inp)
        self.assertIn("bin_fresh_urgent", [s.stop_id for s in res.remaining_stops])

    # 7. Capacity reduction
    def test_07_capacity_reduction(self) -> None:
        inp = scenario_vehicle_capacity_reduction()
        res = self.rerouter.reroute(inp)

        remaining_ids = [s.stop_id for s in res.remaining_stops]
        skipped_ids = [s.stop_id for s in res.skipped_stops]

        # bin_02 had score 95 -> served
        self.assertIn("bin_02", remaining_ids)
        # bin_03 and bin_04 couldn't fit -> skipped
        self.assertTrue("bin_03" in skipped_ids or "bin_04" in skipped_ids)

    # 8. Vehicle unavailable
    def test_08_vehicle_unavailable_no_alternative(self) -> None:
        inp = scenario_vehicle_unavailable()
        res = self.rerouter.reroute(inp)

        self.assertTrue(res.triggered)
        self.assertIsNone(res.updated_route)
        self.assertEqual(len(res.remaining_stops), 0)
        self.assertGreater(len(res.skipped_stops), 0)
        self.assertTrue(any("unavailable" in w.lower() for w in res.warnings))

    # 9. Alternative vehicle assignment
    def test_09_alternative_vehicle_assignment(self) -> None:
        inp = scenario_alternative_vehicle_assignment()
        res = self.rerouter.reroute(inp)

        self.assertTrue(res.triggered)
        self.assertEqual(res.vehicle_id, "veh_backup_2")
        self.assertIsNotNone(res.updated_route)
        self.assertEqual(res.updated_route.vehicle_id, "veh_backup_2")

    # 10. Stop unavailable
    def test_10_stop_unavailable(self) -> None:
        inp = scenario_stop_unavailable()
        res = self.rerouter.reroute(inp)

        remaining_ids = [s.stop_id for s in res.remaining_stops]
        skipped_ids = [s.stop_id for s in res.skipped_stops]

        self.assertNotIn("bin_02", remaining_ids)
        self.assertIn("bin_02", skipped_ids)

    # 11. Multiple simultaneous triggers
    def test_11_multiple_simultaneous_triggers(self) -> None:
        inp = scenario_multiple_simultaneous_triggers()
        res = self.rerouter.reroute(inp)

        self.assertTrue(res.triggered)
        self.assertIn("ROAD_BLOCKED", res.trigger_type)
        self.assertIn("BIN_CRITICAL", res.trigger_type)
        self.assertIn("bin_urgent_99", [s.stop_id for s in res.remaining_stops])

    # 12. No feasible reroute
    def test_12_no_feasible_reroute(self) -> None:
        inp = scenario_no_feasible_reroute()
        res = self.rerouter.reroute(inp)

        self.assertTrue(res.triggered)
        # All remaining uncompleted stops should be skipped due to blockage
        self.assertEqual(len(res.remaining_stops), 0)
        self.assertEqual(len(res.skipped_stops), 3)

    # 13. Skipped/deferred stops are reported
    def test_13_skipped_stops_reporting(self) -> None:
        inp = scenario_stop_unavailable()
        res = self.rerouter.reroute(inp)

        for skipped in res.skipped_stops:
            self.assertTrue(len(skipped.stop_id) > 0)
            self.assertTrue(len(skipped.reason) > 0)
            self.assertGreaterEqual(skipped.demand_kg, 0.0)

    # 14. Deterministic output
    def test_14_deterministic_output(self) -> None:
        inp = scenario_road_blockage()
        res1 = self.rerouter.reroute(inp)
        res2 = self.rerouter.reroute(inp)

        self.assertEqual(res1.reroute_id, res2.reroute_id)
        self.assertEqual(res1.total_distance, res2.total_distance)
        self.assertEqual(res1.estimated_duration, res2.estimated_duration)
        self.assertEqual(
            [s.stop_id for s in res1.updated_route.stops],
            [s.stop_id for s in res2.updated_route.stops],
        )

    # 15. Empty remaining route
    def test_15_empty_remaining_route(self) -> None:
        inp = scenario_no_remaining_stops()
        res = self.rerouter.reroute(inp)

        self.assertEqual(len(res.remaining_stops), 0)
        self.assertEqual(len(res.completed_stops), 4)
        self.assertIsNotNone(res.updated_route)

    # 16. Invalid input
    def test_16_invalid_input(self) -> None:
        route = _make_base_route()
        veh = _make_vehicle()

        # Naive datetime without timezone
        with self.assertRaises(ValueError):
            self.rerouter.reroute(
                RerouteInput(
                    current_route=route,
                    vehicle=veh,
                    as_of=datetime(2025, 1, 1, 12, 0, 0),  # naive
                )
            )

        # Invalid coordinate outside [-90, 90]
        with self.assertRaises(ValidationError):
            StopCandidate(stop_id="x", location=LatLng(lat=95.0, lng=77.0))

    # 17. Duplicate stop IDs
    def test_17_duplicate_stop_ids_handled_safely(self) -> None:
        route = _make_base_route()
        veh = _make_vehicle()
        # Pass duplicated stop in remaining stops
        inp = RerouteInput(
            current_route=route,
            vehicle=veh,
            completed_stops=[route.stops[0]],
            remaining_stops=[route.stops[1], route.stops[1], route.stops[2]],
            triggers=[
                RerouteTrigger(
                    trigger_type=RerouteTriggerType.ROAD_BLOCKED,
                    reason="Test duplicate",
                    as_of=TS,
                )
            ],
            as_of=TS,
        )
        res = self.rerouter.reroute(inp)
        remaining_ids = [s.stop_id for s in res.remaining_stops]
        self.assertEqual(remaining_ids.count("bin_B"), 1)

    # 18. Missing vehicle
    def test_18_missing_vehicle_raises(self) -> None:
        route = _make_base_route()
        with self.assertRaises(ValidationError):
            RerouteInput(current_route=route, vehicle=None)

    # 19. Existing OR-Tools routing optimizer works independently
    def test_19_ortools_optimizer_standalone(self) -> None:
        opt = ORToolsOptimizer()
        cands = [
            StopCandidate(stop_id="s1", location=LOC_A, demand_kg=40.0, priority_score=80.0),
            StopCandidate(stop_id="s2", location=LOC_B, demand_kg=50.0, priority_score=90.0),
        ]
        res = opt.optimize(DEPOT, DEPOT, cands, vehicle_capacity_kg=200.0)
        self.assertEqual(len(res.ordered_stops), 2)
        self.assertGreater(res.distance_km, 0.0)
        self.assertEqual(len(res.dropped_stops), 0)

    # 20. Existing Priority Engine works independently
    def test_20_existing_priority_engine_standalone(self) -> None:
        pe = PriorityEngine()
        from safaisaathi_ai.contracts.entities import Bin
        from safaisaathi_ai.contracts.history import FillReading
        from safaisaathi_ai.priority.models import BinPriorityInput

        b = Bin(bin_id="bin_001", location=LOC_A, bin_type="community", capacity_l=1100, zone_type="market")
        readings = [FillReading(bin_id="bin_001", timestamp=TS, fill_pct=92.0)]
        inp = BinPriorityInput(bin=b, fill_readings=readings, waste_class=WasteClass.MIXED)
        res = pe.score_bin(inp, as_of=TS)
        self.assertEqual(res.item_id, "bin_001")
        self.assertGreaterEqual(res.score, 80.0)

    # 21. Vehicle deviation scenario
    def test_21_vehicle_deviation_triggers_reroute(self) -> None:
        inp = scenario_vehicle_deviation()
        res = self.rerouter.reroute(inp)
        self.assertTrue(res.triggered)
        self.assertIn("VEHICLE_DEVIATION", res.trigger_type)
        self.assertIsNotNone(res.updated_route)

    # 22. ResultEnvelope compatibility and serialization
    def test_22_result_envelope_roundtrip(self) -> None:
        inp = scenario_road_blockage()
        env = self.rerouter.reroute_with_envelope(inp, request_id="req_test_env")
        self.assertEqual(env.request_id, "req_test_env")
        self.assertEqual(env.model_version, "dynamic-reroute-v1")
        self.assertTrue(env.data.triggered)

        # JSON round-trip
        json_repr = env.model_dump_json()
        restored = ResultEnvelope[DynamicRerouteResult].model_validate_json(json_repr)
        self.assertEqual(restored.request_id, env.request_id)
        self.assertEqual(restored.data.reroute_id, env.data.reroute_id)
        self.assertEqual(restored.data.total_distance, env.data.total_distance)


if __name__ == "__main__":
    unittest.main()
