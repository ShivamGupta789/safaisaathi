"""Tests for Step 4: OR-Tools route optimization (unittest style: runs under pytest too).

Tests marked [solver] call OR-Tools; the rest (geometry, matrices, validation, early
exits) do not. Exact stop order is only asserted where the geometry makes the optimum
unambiguous; elsewhere the tests assert invariants (capacity, coverage, distances).
"""
import math
import unittest
from datetime import datetime, timedelta, timezone

from pydantic import ValidationError

from safaisaathi_ai.contracts import (
    Bin, LatLng, Route, RouteOptimizationResult, RouteStop, Vehicle, WasteRequest,
)
from safaisaathi_ai.routing import (
    DEFAULT_MOCK_START_TIME, RouteOptimizer, RoutingConfig, RoutingDepot, RoutingRequest,
    RoutingStop, build_matrices, haversine_km, load_mock_routing_request, load_mock_stops,
    optimize_routes,
)

T0 = datetime(2025, 1, 1, 6, 0, tzinfo=timezone.utc)
DEPOT = RoutingDepot(depot_id="depot", location=LatLng(lat=0.0, lng=0.0))
KM_PER_DEG = math.radians(1.0) * 6371.0088  # one degree of arc on the equator / a meridian


def veh(vid, cap):
    return Vehicle(vehicle_id=vid, capacity_kg=cap)


def stop(sid, lng, demand=10.0, lat=0.0, svc=None):
    return RoutingStop(stop_id=sid, location=LatLng(lat=lat, lng=lng),
                       demand_kg=demand, service_time_min=svc)


def make_request(vehicles, stops, **cfg):
    cfg.setdefault("road_factor", 1.0)  # pure haversine unless a test says otherwise
    return RoutingRequest(depot=DEPOT, vehicles=vehicles, stops=stops, start_time=T0,
                          config=RoutingConfig(**cfg))


def served_ids(result):
    return [s.stop_id for r in result.routes for s in r.stops]


# ------------------------------------------------------------------ geometry
class TestHaversine(unittest.TestCase):
    def test_same_point_is_zero(self):
        self.assertEqual(haversine_km(20.0, 77.0, 20.0, 77.0), 0.0)

    def test_one_degree_on_equator_and_meridian(self):
        self.assertAlmostEqual(haversine_km(0, 0, 0, 1), KM_PER_DEG, places=6)
        self.assertAlmostEqual(haversine_km(0, 0, 1, 0), KM_PER_DEG, places=6)
        self.assertAlmostEqual(KM_PER_DEG, 111.195, places=2)

    def test_symmetric(self):
        a, b = (20.0, 77.0), (20.03, 77.05)
        self.assertAlmostEqual(haversine_km(*a, *b), haversine_km(*b, *a), places=12)

    def test_antipodal_points_do_not_crash(self):
        self.assertAlmostEqual(haversine_km(0, 0, 0, 180), math.pi * 6371.0088, places=4)


class TestBuildMatrices(unittest.TestCase):
    LOCS = [LatLng(lat=0, lng=0), LatLng(lat=0, lng=0.1), LatLng(lat=0, lng=0.2)]

    def test_distance_matrix_is_integer_symmetric_zero_diagonal(self):
        dist, _ = build_matrices(self.LOCS, 1.0, 36.0)
        for i in range(3):
            self.assertEqual(dist[i][i], 0)
            for j in range(3):
                self.assertIsInstance(dist[i][j], int)
                self.assertEqual(dist[i][j], dist[j][i])

    def test_distance_matches_haversine_in_metres(self):
        dist, _ = build_matrices(self.LOCS, 1.0, 36.0)
        self.assertAlmostEqual(dist[0][1], haversine_km(0, 0, 0, 0.1) * 1000, delta=1)
        self.assertAlmostEqual(dist[0][2], haversine_km(0, 0, 0, 0.2) * 1000, delta=1)

    def test_road_factor_scales_distance(self):
        d1, _ = build_matrices(self.LOCS, 1.0, 36.0)
        d2, _ = build_matrices(self.LOCS, 1.5, 36.0)
        self.assertAlmostEqual(d2[0][1], 1.5 * d1[0][1], delta=1)

    def test_travel_seconds_follow_speed(self):
        dist, travel = build_matrices(self.LOCS, 1.0, 36.0)  # 36 km/h = 10 m/s
        self.assertEqual(travel[0][1], round(dist[0][1] / 10))
        _, slow = build_matrices(self.LOCS, 1.0, 18.0)  # half the speed
        self.assertAlmostEqual(slow[0][1], 2 * travel[0][1], delta=1)


# ---------------------------------------------------------------- validation
class TestInputValidation(unittest.TestCase):
    def base(self, **over):
        kw = dict(depot=DEPOT, vehicles=[veh("v1", 100)], stops=[stop("s1", 0.01)], start_time=T0)
        kw.update(over)
        return kw

    def test_valid_request_builds(self):
        self.assertEqual(len(RoutingRequest(**self.base()).stops), 1)

    def test_invalid_requests_are_rejected(self):
        bad = {
            "no vehicles": self.base(vehicles=[]),
            "duplicate vehicle ids": self.base(vehicles=[veh("v1", 100), veh("v1", 50)]),
            "duplicate stop ids": self.base(stops=[stop("s1", 0.01), stop("s1", 0.02)]),
            "stop id equals depot id": self.base(stops=[stop("depot", 0.01)]),
            "naive start_time": self.base(start_time=datetime(2025, 1, 1, 6, 0)),
            "missing depot": {k: v for k, v in self.base().items() if k != "depot"},
            "infinite vehicle capacity": self.base(vehicles=[veh("v1", math.inf)]),
            "huge vehicle capacity": self.base(vehicles=[veh("v1", 1e12)]),
            "extra field": dict(self.base(), bogus=1),
        }
        for name, kw in bad.items():
            with self.subTest(name):
                with self.assertRaises(ValidationError):
                    RoutingRequest(**kw)

    def test_invalid_stops_are_rejected(self):
        loc = {"lat": 0.0, "lng": 0.01}
        bad = {
            "negative demand": dict(stop_id="s", location=loc, demand_kg=-1),
            "nan demand": dict(stop_id="s", location=loc, demand_kg=float("nan")),
            "infinite demand": dict(stop_id="s", location=loc, demand_kg=math.inf),
            "huge demand": dict(stop_id="s", location=loc, demand_kg=1e12),
            "empty id": dict(stop_id="  ", location=loc, demand_kg=1),
            "latitude out of range": dict(stop_id="s", location={"lat": 91, "lng": 0}, demand_kg=1),
            "longitude out of range": dict(stop_id="s", location={"lat": 0, "lng": 181}, demand_kg=1),
            "negative service time": dict(stop_id="s", location=loc, demand_kg=1, service_time_min=-1),
            "missing demand": dict(stop_id="s", location=loc),
            "extra field": dict(stop_id="s", location=loc, demand_kg=1, bogus=1),
        }
        for name, kw in bad.items():
            with self.subTest(name):
                with self.assertRaises(ValidationError):
                    RoutingStop(**kw)

    def test_invalid_config_is_rejected(self):
        bad = [
            dict(average_speed_kmh=0), dict(average_speed_kmh=-5),
            dict(average_speed_kmh=float("nan")), dict(road_factor=0.9),
            dict(default_service_time_min=-1), dict(max_route_duration_min=0),
            dict(solver_time_limit_s=0), dict(bogus=1),
        ]
        for kw in bad:
            with self.subTest(kw):
                with self.assertRaises(ValidationError):
                    RoutingConfig(**kw)

    def test_zero_demand_is_allowed(self):
        self.assertEqual(stop("s", 0.01, demand=0).demand_kg, 0)

    def test_request_is_immutable(self):
        r = RoutingRequest(**self.base())
        with self.assertRaises(ValidationError):
            r.start_time = T0

    def test_optimizer_rejects_wrong_type(self):
        for bad in ("nope", 123, None, [1]):
            with self.subTest(bad):
                with self.assertRaises(TypeError):
                    RouteOptimizer().optimize(bad)

    def test_optimizer_rejects_invalid_dict(self):
        with self.assertRaises(ValidationError):
            RouteOptimizer().optimize({"depot": {}})


class TestStopFactories(unittest.TestCase):
    def test_from_bin_reuses_bin_contract(self):
        b = Bin(bin_id="bin_x", location=LatLng(lat=20.0, lng=77.0))
        s = RoutingStop.from_bin(b, demand_kg=40, service_time_min=3)
        self.assertEqual((s.stop_id, s.demand_kg, s.service_time_min), ("bin_x", 40, 3))
        self.assertEqual(s.location, b.location)

    def test_from_request_reuses_waste_request_contract(self):
        r = WasteRequest(request_id="req_x", location=LatLng(lat=20.0, lng=77.0),
                         category="missed_pickup", status="open", created_at=T0)
        s = RoutingStop.from_request(r, demand_kg=75)
        self.assertEqual((s.stop_id, s.demand_kg, s.service_time_min), ("req_x", 75, None))


# ----------------------------------------------- early exits (no solver call)
class TestEarlyExits(unittest.TestCase):
    def test_zero_stops(self):
        result = RouteOptimizer().optimize(make_request([veh("v1", 100)], []))
        self.assertIsInstance(result, RouteOptimizationResult)
        self.assertEqual(result.routes, [])
        self.assertEqual(result.dropped_stop_ids, [])
        self.assertEqual(result.total_distance_km, 0.0)

    def test_all_stops_impossible_returns_no_routes(self):
        req = make_request([veh("v1", 100), veh("v2", 50)],
                           [stop("big1", 0.01, 101), stop("big2", 0.02, 5000)])
        result = RouteOptimizer().optimize(req)
        self.assertEqual(result.routes, [])
        self.assertEqual(result.dropped_stop_ids, ["big1", "big2"])
        self.assertEqual(result.total_distance_km, 0.0)


# ------------------------------------------------------------------ [solver]
class TestSingleVehicle(unittest.TestCase):
    def test_one_stop(self):
        result = RouteOptimizer().optimize(make_request([veh("v1", 100)], [stop("s1", 0.1, 40)]))
        self.assertEqual(len(result.routes), 1)
        route = result.routes[0]
        self.assertEqual(route.vehicle_id, "v1")
        self.assertEqual([s.stop_id for s in route.stops], ["s1"])
        self.assertEqual(route.stops[0].load_after_kg, 40)
        self.assertEqual(result.dropped_stop_ids, [])
        # depot -> stop -> depot
        self.assertAlmostEqual(route.distance_km, 2 * 0.1 * KM_PER_DEG, delta=0.01)
        self.assertEqual(result.total_distance_km, route.distance_km)

    def test_multiple_stops_on_a_line(self):
        stops = [stop("s1", 0.01, 10), stop("s2", 0.02, 20), stop("s3", 0.03, 30)]
        result = RouteOptimizer().optimize(make_request([veh("v1", 1000)], stops))
        self.assertEqual(len(result.routes), 1)
        order = [s.stop_id for s in result.routes[0].stops]
        # out-and-back along a line: either direction is optimal (equal distance)
        self.assertIn(order, (["s1", "s2", "s3"], ["s3", "s2", "s1"]))
        self.assertAlmostEqual(result.routes[0].distance_km, 2 * 0.03 * KM_PER_DEG, delta=0.01)
        self.assertEqual(result.dropped_stop_ids, [])

    def test_load_after_kg_is_cumulative_pickup(self):
        demand = {"s1": 10.0, "s2": 20.5, "s3": 30.25}
        stops = [stop(k, 0.01 * (i + 1), v) for i, (k, v) in enumerate(demand.items())]
        route = RouteOptimizer().optimize(make_request([veh("v1", 1000)], stops)).routes[0]
        running = 0.0
        for s in route.stops:
            running += demand[s.stop_id]
            self.assertAlmostEqual(s.load_after_kg, running, places=3)
        self.assertAlmostEqual(route.stops[-1].load_after_kg, 60.75, places=3)

    def test_route_stops_carry_location(self):
        s1 = stop("s1", 0.01)
        route = RouteOptimizer().optimize(make_request([veh("v1", 100)], [s1])).routes[0]
        self.assertEqual(route.stops[0].location, s1.location)

    def test_unused_vehicles_are_omitted(self):
        result = RouteOptimizer().optimize(
            make_request([veh("v1", 100), veh("v2", 100), veh("v3", 100)], [stop("s1", 0.01, 10)]))
        self.assertEqual(len(result.routes), 1)

    def test_demand_equal_to_capacity_is_served(self):
        result = RouteOptimizer().optimize(make_request([veh("v1", 100)], [stop("s1", 0.01, 100)]))
        self.assertEqual(served_ids(result), ["s1"])
        self.assertEqual(result.dropped_stop_ids, [])

    def test_zero_demand_stop_is_served(self):
        result = RouteOptimizer().optimize(make_request([veh("v1", 100)], [stop("s1", 0.01, 0)]))
        self.assertEqual(served_ids(result), ["s1"])

    def test_dict_input_is_accepted(self):
        req = make_request([veh("v1", 100)], [stop("s1", 0.01, 10)])
        result = RouteOptimizer().optimize(req.model_dump())
        self.assertEqual(served_ids(result), ["s1"])

    def test_optimize_routes_wrapper_matches_class(self):
        req = make_request([veh("v1", 100)], [stop("s1", 0.01, 10), stop("s2", 0.02, 10)])
        self.assertEqual(optimize_routes(req).model_dump(), RouteOptimizer().optimize(req).model_dump())

    def test_request_is_not_mutated(self):
        req = make_request([veh("v1", 100)], [stop("s1", 0.01, 10), stop("s2", 0.02, 10)])
        before = req.model_dump()
        RouteOptimizer().optimize(req)
        self.assertEqual(req.model_dump(), before)


class TestDistanceAndTime(unittest.TestCase):
    ONE_WAY_KM = 0.1 * KM_PER_DEG  # stop 0.1 degrees east of the depot

    def run_one(self, **cfg):
        req = make_request([veh("v1", 100)], [stop("s1", 0.1, 10, svc=cfg.pop("svc", None))], **cfg)
        return RouteOptimizer().optimize(req)

    def test_distance_is_round_trip_haversine(self):
        result = self.run_one()
        self.assertAlmostEqual(result.routes[0].distance_km, 2 * self.ONE_WAY_KM, delta=0.01)

    def test_road_factor_increases_distance(self):
        straight = self.run_one(road_factor=1.0).routes[0].distance_km
        winding = self.run_one(road_factor=1.5).routes[0].distance_km
        self.assertAlmostEqual(winding, 1.5 * straight, delta=0.01)

    def test_duration_is_travel_plus_service(self):
        result = self.run_one(average_speed_kmh=30, svc=5)
        travel_min = 2 * self.ONE_WAY_KM / 30 * 60
        self.assertAlmostEqual(result.routes[0].duration_min, travel_min + 5, delta=0.1)

    def test_duration_without_service_time(self):
        result = self.run_one(average_speed_kmh=30)
        self.assertAlmostEqual(result.routes[0].duration_min,
                               2 * self.ONE_WAY_KM / 30 * 60, delta=0.1)

    def test_default_service_time_applies_when_stop_has_none(self):
        with_default = self.run_one(average_speed_kmh=30, default_service_time_min=7)
        without = self.run_one(average_speed_kmh=30)
        self.assertAlmostEqual(with_default.routes[0].duration_min - without.routes[0].duration_min,
                               7, delta=0.05)

    def test_stop_service_time_overrides_default(self):
        result = self.run_one(average_speed_kmh=30, default_service_time_min=7, svc=2)
        base = self.run_one(average_speed_kmh=30).routes[0].duration_min
        self.assertAlmostEqual(result.routes[0].duration_min - base, 2, delta=0.05)

    def test_faster_speed_means_shorter_duration(self):
        slow = self.run_one(average_speed_kmh=15).routes[0].duration_min
        fast = self.run_one(average_speed_kmh=60).routes[0].duration_min
        self.assertAlmostEqual(slow, 4 * fast, delta=0.1)

    def test_eta_is_arrival_time_from_start_time(self):
        result = self.run_one(average_speed_kmh=30, svc=5)
        eta = result.routes[0].stops[0].eta
        self.assertEqual(eta.utcoffset(), timedelta(0))
        self.assertAlmostEqual((eta - T0).total_seconds(),
                               self.ONE_WAY_KM / 30 * 3600, delta=2)  # service not included

    def test_second_eta_includes_service_at_first_stop(self):
        stops = [stop("s1", 0.1, 10, svc=5), stop("s2", 0.2, 10, svc=5)]
        route = RouteOptimizer().optimize(
            make_request([veh("v1", 100)], stops, average_speed_kmh=30)).routes[0]
        by_id = {s.stop_id: s for s in route.stops}
        first, second = route.stops[0], route.stops[1]
        gap = (second.eta - first.eta).total_seconds()
        leg_s = 0.1 * KM_PER_DEG / 30 * 3600
        self.assertAlmostEqual(gap, 300 + leg_s, delta=3)
        self.assertEqual(set(by_id), {"s1", "s2"})

    def test_etas_never_decrease_along_a_route(self):
        stops = [stop(f"s{i}", 0.01 * i, 5, svc=2) for i in range(1, 7)]
        route = RouteOptimizer().optimize(make_request([veh("v1", 1000)], stops)).routes[0]
        etas = [s.eta for s in route.stops]
        self.assertEqual(etas, sorted(etas))
        self.assertGreaterEqual(etas[0], T0)

    def test_start_time_shifts_all_etas(self):
        later = T0 + timedelta(hours=3)
        base = make_request([veh("v1", 100)], [stop("s1", 0.05, 10)])
        shifted = base.model_copy(update={"start_time": later})
        e0 = RouteOptimizer().optimize(base).routes[0].stops[0].eta
        e1 = RouteOptimizer().optimize(shifted).routes[0].stops[0].eta
        self.assertEqual(e1 - e0, timedelta(hours=3))

    def test_max_route_duration_drops_unreachable_stop(self):
        stops = [stop("near", 0.01, 10), stop("far", 0.5, 10)]  # far: ~55 km each way
        result = RouteOptimizer().optimize(
            make_request([veh("v1", 100)], stops, average_speed_kmh=36, max_route_duration_min=60))
        self.assertEqual(served_ids(result), ["near"])
        self.assertEqual(result.dropped_stop_ids, ["far"])
        self.assertLessEqual(result.routes[0].duration_min, 60)


class TestMultipleVehiclesAndCapacity(unittest.TestCase):
    def test_capacity_forces_two_vehicles(self):
        stops = [stop("east", 0.01, 80), stop("west", -0.01, 80)]
        result = RouteOptimizer().optimize(make_request([veh("v1", 100), veh("v2", 100)], stops))
        self.assertEqual(len(result.routes), 2)
        self.assertEqual({r.vehicle_id for r in result.routes}, {"v1", "v2"})
        for r in result.routes:
            self.assertEqual(len(r.stops), 1)
        self.assertEqual(sorted(served_ids(result)), ["east", "west"])
        self.assertEqual(result.dropped_stop_ids, [])

    def test_total_distance_is_sum_of_routes(self):
        stops = [stop("east", 0.01, 80), stop("west", -0.02, 80)]
        result = RouteOptimizer().optimize(make_request([veh("v1", 100), veh("v2", 100)], stops))
        self.assertAlmostEqual(result.total_distance_km,
                               sum(r.distance_km for r in result.routes), places=3)
        self.assertAlmostEqual(result.total_distance_km, 2 * (0.01 + 0.02) * KM_PER_DEG, delta=0.02)

    def test_different_capacities_are_respected(self):
        caps = {"small": 100.0, "medium": 200.0, "large": 300.0}
        demands = [60, 70, 80, 90, 100, 110, 120, 130]
        stops = [stop(f"s{i}", 0.01 * (i + 1) * (1 if i % 2 else -1), d)
                 for i, d in enumerate(demands)]
        result = RouteOptimizer().optimize(make_request([veh(k, c) for k, c in caps.items()], stops))
        for r in result.routes:
            self.assertLessEqual(r.stops[-1].load_after_kg, caps[r.vehicle_id] + 1e-9)
            loads = [s.load_after_kg for s in r.stops]
            self.assertEqual(loads, sorted(loads))
        self._assert_partition(stops, result)

    def test_aggregate_capacity_forces_a_drop(self):
        stops = [stop("a", 0.01, 80), stop("b", 0.02, 80), stop("c", 0.03, 80)]
        result = RouteOptimizer().optimize(make_request([veh("v1", 100), veh("v2", 100)], stops))
        self.assertEqual(len(served_ids(result)), 2)
        self.assertEqual(len(result.dropped_stop_ids), 1)
        self._assert_partition(stops, result)

    def test_nearest_stop_is_kept_when_only_one_fits(self):
        stops = [stop("near", 0.01, 60), stop("far", 0.02, 60)]
        result = RouteOptimizer().optimize(make_request([veh("v1", 100)], stops))
        self.assertEqual(served_ids(result), ["near"])
        self.assertEqual(result.dropped_stop_ids, ["far"])

    def test_impossible_stop_is_dropped_others_served(self):
        stops = [stop("ok1", 0.01, 50), stop("too_big", 0.02, 500), stop("ok2", 0.03, 50)]
        result = RouteOptimizer().optimize(make_request([veh("v1", 100)], stops))
        self.assertEqual(result.dropped_stop_ids, ["too_big"])
        self.assertEqual(sorted(served_ids(result)), ["ok1", "ok2"])

    def test_stop_fits_only_the_larger_vehicle(self):
        stops = [stop("heavy", 0.01, 150)]
        result = RouteOptimizer().optimize(make_request([veh("small", 100), veh("big", 200)], stops))
        self.assertEqual([r.vehicle_id for r in result.routes], ["big"])
        self.assertEqual(result.dropped_stop_ids, [])

    def test_dropped_ids_follow_input_order(self):
        stops = [stop("big2", 0.02, 900), stop("ok", 0.01, 10), stop("big1", 0.03, 800)]
        result = RouteOptimizer().optimize(make_request([veh("v1", 100)], stops))
        self.assertEqual(result.dropped_stop_ids, ["big2", "big1"])

    def _assert_partition(self, stops, result):
        served, dropped = served_ids(result), result.dropped_stop_ids
        self.assertEqual(len(served), len(set(served)))  # no stop visited twice
        self.assertFalse(set(served) & set(dropped))
        self.assertEqual(sorted(served + dropped), sorted(s.stop_id for s in stops))


class TestDeterminism(unittest.TestCase):
    def request(self):
        stops = [stop(f"s{i}", 0.004 * ((i * 7) % 11 - 5), 40 + 10 * (i % 4),
                      lat=0.003 * ((i * 5) % 7 - 3)) for i in range(12)]
        return make_request([veh("v1", 200), veh("v2", 150), veh("v3", 150)], stops,
                            default_service_time_min=3)

    def test_repeated_runs_give_identical_output(self):
        req = self.request()
        first = RouteOptimizer().optimize(req).model_dump()
        for _ in range(3):
            self.assertEqual(RouteOptimizer().optimize(req).model_dump(), first)

    def test_equal_requests_give_identical_output(self):
        a = RouteOptimizer().optimize(self.request()).model_dump()
        b = RouteOptimizer().optimize(self.request()).model_dump()
        self.assertEqual(a, b)

    def test_mock_scenario_is_deterministic(self):
        req = load_mock_routing_request()
        self.assertEqual(RouteOptimizer().optimize(req).model_dump(),
                         RouteOptimizer().optimize(req).model_dump())


class TestOutputContract(unittest.TestCase):
    def result(self):
        stops = [stop("a", 0.01, 80, svc=3), stop("b", -0.01, 80, svc=3), stop("c", 0.02, 500)]
        return RouteOptimizer().optimize(make_request([veh("v1", 100), veh("v2", 100)], stops))

    def test_types_match_existing_contract(self):
        result = self.result()
        self.assertIsInstance(result, RouteOptimizationResult)
        for r in result.routes:
            self.assertIsInstance(r, Route)
            for s in r.stops:
                self.assertIsInstance(s, RouteStop)

    def test_result_round_trips_through_the_contract(self):
        result = self.result()
        again = RouteOptimizationResult.model_validate(result.model_dump())
        self.assertEqual(again, result)
        self.assertEqual(RouteOptimizationResult.model_validate_json(result.model_dump_json()), result)

    def test_every_field_is_populated_and_sane(self):
        for r in self.result().routes:
            self.assertGreater(r.distance_km, 0)
            self.assertGreater(r.duration_min, 0)
            self.assertTrue(r.stops)
            for s in r.stops:
                self.assertIsNotNone(s.eta)
                self.assertIsNotNone(s.eta.tzinfo)
                self.assertIsNotNone(s.load_after_kg)
                self.assertIsNotNone(s.location)
                self.assertGreaterEqual(s.load_after_kg, 0)

    def test_contract_is_unchanged_extra_fields_still_forbidden(self):
        with self.assertRaises(ValidationError):
            RouteOptimizationResult(routes=[], bogus=1)

    def test_empty_result_is_valid_contract(self):
        r = RouteOptimizer().optimize(make_request([veh("v1", 100)], []))
        self.assertEqual(RouteOptimizationResult.model_validate(r.model_dump()), r)


# ------------------------------------------------------------------ mock data
class TestMockData(unittest.TestCase):
    def test_mock_stops_file_is_valid(self):
        stops = load_mock_stops()
        self.assertGreaterEqual(len(stops), 10)
        self.assertEqual(len({s.stop_id for s in stops}), len(stops))
        self.assertTrue(all(s.demand_kg >= 0 and s.service_time_min is not None for s in stops))

    def test_mock_request_uses_existing_vehicles_and_depot(self):
        req = load_mock_routing_request()
        self.assertEqual(req.depot.depot_id, "fac_depot_1")
        self.assertEqual(req.depot.location, LatLng(lat=20.0, lng=77.0))
        caps = {v.vehicle_id: v.capacity_kg for v in req.vehicles}
        self.assertEqual(caps, {"veh_001": 3000, "veh_002": 1500})
        self.assertEqual(req.start_time, DEFAULT_MOCK_START_TIME)

    def test_mock_has_an_oversized_stop_and_mixed_demands(self):
        req = load_mock_routing_request()
        max_cap = max(v.capacity_kg for v in req.vehicles)
        self.assertTrue(any(s.demand_kg > max_cap for s in req.stops))
        self.assertGreater(len({s.demand_kg for s in req.stops}), 5)

    def test_mock_unknown_depot_is_rejected(self):
        with self.assertRaises(Exception):
            load_mock_routing_request(depot_id="nope")

    def test_optimizing_the_mock_scenario(self):
        req = load_mock_routing_request()
        result = RouteOptimizer().optimize(req)
        caps = {v.vehicle_id: v.capacity_kg for v in req.vehicles}
        self.assertIn("stop_099", result.dropped_stop_ids)  # 3400 kg > every vehicle
        served, dropped = served_ids(result), result.dropped_stop_ids
        self.assertEqual(sorted(served + dropped), sorted(s.stop_id for s in req.stops))
        self.assertTrue(result.routes)
        for r in result.routes:
            self.assertIn(r.vehicle_id, caps)
            self.assertLessEqual(r.stops[-1].load_after_kg, caps[r.vehicle_id] + 1e-9)
            self.assertGreater(r.distance_km, 0)
        self.assertEqual(len({r.vehicle_id for r in result.routes}), len(result.routes))
        RouteOptimizationResult.model_validate(result.model_dump())


if __name__ == "__main__":
    unittest.main()
