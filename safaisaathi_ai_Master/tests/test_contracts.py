import unittest
from datetime import datetime, timezone

from pydantic import ValidationError

from safaisaathi_ai.contracts import (
    AnomalyResult, Bin, ClassificationResult, CollectionRecord, DataEnvelope, Detection,
    DumpingEvent, Facility, FillReading, LatLng, Level, OverflowPredictionResult,
    PriorityResult, RecommendationResult, ResultEnvelope, Route, RouteOptimizationResult,
    RouteStop, SlaRecord, SlaRiskResult, Vehicle, WasteClass, WasteForecastResult,
    WasteRequest,
)
from safaisaathi_ai.contracts.outputs import BoundingBox, ForecastPoint
from safaisaathi_ai.data_providers import LocalProvider, Resource

TS = "2025-01-01T12:00:00Z"
NOW = datetime(2025, 1, 1, 12, tzinfo=timezone.utc)
LOC = {"lat": 20.0, "lng": 77.0}


class TestCommon(unittest.TestCase):
    def test_latlng_valid_and_bounds(self):
        self.assertEqual(LatLng(lat=20, lng=77).lat, 20)
        with self.assertRaises(ValidationError):
            LatLng(lat=91, lng=0)
        with self.assertRaises(ValidationError):
            LatLng(lat=0, lng=181)

    def test_latlng_requires_both(self):
        with self.assertRaises(ValidationError):
            LatLng(lat=1)

    def test_numeric_id_is_rejected_and_empty_id_is_rejected(self):
        with self.assertRaises(ValidationError):
            Bin(bin_id=123, location=LOC)
        with self.assertRaises(ValidationError):
            Bin(bin_id="  ", location=LOC)

    def test_data_envelope_generic(self):
        env = DataEnvelope[Bin].model_validate(
            {"data": [{"bin_id": "b1", "location": LOC}], "meta": {"count": 1}}
        )
        self.assertEqual(env.data[0].bin_id, "b1")
        self.assertEqual(env.meta["count"], 1)

    def test_waste_class_values(self):
        self.assertEqual(WasteClass("e-waste"), WasteClass.E_WASTE)
        self.assertEqual({c.value for c in WasteClass},
                         {"plastic", "paper", "glass", "metal", "organic", "e-waste", "mixed"})


class TestEntities(unittest.TestCase):
    def test_bin_valid_minimal_and_extra_ignored(self):
        b = Bin.model_validate({"bin_id": "b1", "location": LOC, "unknown_field": 1})
        self.assertIsNone(b.ward_id)
        self.assertNotIn("unknown_field", b.model_dump())

    def test_bin_required_and_invalid(self):
        with self.assertRaises(ValidationError):
            Bin(bin_id="b1")  # no location
        with self.assertRaises(ValidationError):
            Bin(bin_id="b1", location=LOC, capacity_l=0)

    def test_request_valid_and_invalid(self):
        r = WasteRequest(request_id="r1", location=LOC, category="missed_pickup",
                         status="open", created_at=TS)
        self.assertEqual(r.created_at.utcoffset().total_seconds(), 0)
        with self.assertRaises(ValidationError):  # missing status
            WasteRequest(request_id="r1", location=LOC, category="x", created_at=TS)
        with self.assertRaises(ValidationError):  # resolved before created
            WasteRequest(request_id="r1", location=LOC, category="x", status="open",
                         created_at=TS, resolved_at="2025-01-01T11:00:00Z")

    def test_vehicle(self):
        v = Vehicle(vehicle_id="v1", capacity_kg=1500)
        self.assertIsNone(v.location)
        with self.assertRaises(ValidationError):
            Vehicle(vehicle_id="v1", capacity_kg=0)
        with self.assertRaises(ValidationError):
            Vehicle(vehicle_id="v1", capacity_kg=10,
                    shift_start="2025-01-01T10:00:00Z", shift_end="2025-01-01T09:00:00Z")

    def test_facility(self):
        f = Facility(facility_id="f1", facility_type="depot", location=LOC)
        self.assertEqual(f.location.lat, 20.0)
        with self.assertRaises(ValidationError):
            Facility(facility_id="f1", location=LOC)


class TestHistory(unittest.TestCase):
    def test_fill_reading(self):
        self.assertEqual(FillReading(bin_id="b1", timestamp=TS, fill_pct=55.5).fill_pct, 55.5)
        with self.assertRaises(ValidationError):
            FillReading(bin_id="b1", timestamp=TS, fill_pct=101)
        with self.assertRaises(ValidationError):
            FillReading(bin_id="b1", fill_pct=10)  # no timestamp

    def test_naive_timestamp_rejected(self):
        with self.assertRaises(ValidationError):
            FillReading(bin_id="b1", timestamp="2025-01-01T12:00:00", fill_pct=10)

    def test_collection_record(self):
        CollectionRecord(bin_id="b1", collected_at=TS, kg_collected=0)
        with self.assertRaises(ValidationError):
            CollectionRecord(bin_id="b1", collected_at=TS, kg_collected=-1)

    def test_sla_record(self):
        s = SlaRecord(request_id="r1", category="x", created_at=TS, sla_hours=12, breached=True)
        self.assertTrue(s.breached)
        with self.assertRaises(ValidationError):
            SlaRecord(request_id="r1", category="x", created_at=TS, sla_hours=0)
        with self.assertRaises(ValidationError):
            SlaRecord(request_id="r1", category="x", created_at=TS, sla_hours=12,
                      resolved_at="2025-01-01T00:00:00Z")

    def test_dumping_event(self):
        DumpingEvent(event_id="d1", location=LOC, timestamp=TS)
        with self.assertRaises(ValidationError):
            DumpingEvent(event_id="d1", timestamp=TS)


class TestOutputs(unittest.TestCase):
    def test_classification_keeps_raw_and_mapped_labels(self):
        det = Detection(raw_label="biological", mapped_label="organic", confidence=0.8)
        res = ClassificationResult(label="organic", raw_label="biological", confidence=0.8,
                                   model_name="m", mapping_version="v1", detections=[det])
        d = res.model_dump(mode="json")
        self.assertEqual(d["detections"][0]["raw_label"], "biological")
        self.assertEqual(d["detections"][0]["mapped_label"], "organic")
        self.assertEqual(d["label"], "organic")

    def test_classification_invalid(self):
        with self.assertRaises(ValidationError):  # raw label is not a SafaiSaathi class
            Detection(raw_label="cardboard", mapped_label="cardboard", confidence=0.5)
        with self.assertRaises(ValidationError):
            Detection(raw_label="x", mapped_label="plastic", confidence=1.5)
        with self.assertRaises(ValidationError):  # required model_name missing
            ClassificationResult(label="plastic", confidence=0.5, mapping_version="v1")
        with self.assertRaises(ValidationError):
            BoundingBox(x_min=5, y_min=0, x_max=1, y_max=1)

    def test_classification_serialises_e_waste_value(self):
        res = ClassificationResult(label="e-waste", confidence=0.9, model_name="m",
                                   mapping_version="v1", hazard_flag=True)
        self.assertEqual(res.model_dump(mode="json")["label"], "e-waste")
        self.assertIsNone(res.raw_label)

    def test_outputs_reject_unknown_fields(self):
        with self.assertRaises(ValidationError):
            PriorityResult(item_id="b1", item_type="bin", score=50, rank=1, typo_field=1)

    def test_overflow(self):
        o = OverflowPredictionResult(bin_id="b1", overflow_probability=0.7, horizon_hours=6,
                                     risk_level="high")
        self.assertEqual(o.risk_level, Level.HIGH)
        with self.assertRaises(ValidationError):
            OverflowPredictionResult(bin_id="b1", overflow_probability=1.2, horizon_hours=6,
                                     risk_level="high")
        with self.assertRaises(ValidationError):
            OverflowPredictionResult(bin_id="b1", overflow_probability=0.5, horizon_hours=6,
                                     risk_level="urgent")

    def test_forecast(self):
        f = WasteForecastResult(ward_id="w1", points=[
            ForecastPoint(timestamp=TS, predicted_kg=100, lower_kg=90, upper_kg=110)])
        self.assertEqual(f.granularity, "daily")
        with self.assertRaises(ValidationError):
            WasteForecastResult(ward_id="w1", points=[])
        with self.assertRaises(ValidationError):
            ForecastPoint(timestamp=TS, predicted_kg=100, lower_kg=120, upper_kg=110)

    def test_sla_risk(self):
        s = SlaRiskResult(request_id="r1", breach_probability=0.4, risk_level="medium",
                          hours_remaining=-2.5)
        self.assertEqual(s.top_factors, [])
        with self.assertRaises(ValidationError):
            SlaRiskResult(request_id="r1", breach_probability=-0.1, risk_level="low")

    def test_priority(self):
        PriorityResult(item_id="b1", item_type="bin", score=87.5, rank=1)
        with self.assertRaises(ValidationError):
            PriorityResult(item_id="b1", item_type="bin", score=120, rank=1)
        with self.assertRaises(ValidationError):
            PriorityResult(item_id="b1", item_type="bin", score=50, rank=0)
        with self.assertRaises(ValidationError):
            PriorityResult(item_id="b1", item_type="truck", score=50, rank=1)

    def test_route_result(self):
        r = RouteOptimizationResult(
            routes=[Route(vehicle_id="v1", distance_km=3.2, duration_min=25,
                          stops=[RouteStop(stop_id="b1", eta=TS, load_after_kg=120)])],
            dropped_stop_ids=["b9"])
        self.assertEqual(r.total_distance_km, 0.0)
        with self.assertRaises(ValidationError):
            Route(vehicle_id="v1", stops=[], distance_km=-1, duration_min=5)
        with self.assertRaises(ValidationError):
            RouteOptimizationResult()  # routes is required

    def test_anomaly(self):
        AnomalyResult(entity_id="b1", entity_type="bin", is_anomaly=True, score=-0.4,
                      detected_at=TS, anomaly_type="stuck_sensor")
        with self.assertRaises(ValidationError):
            AnomalyResult(entity_id="b1", entity_type="bin", is_anomaly=True, score=0.1,
                          detected_at="2025-01-01T12:00:00")  # naive

    def test_recommendation(self):
        r = RecommendationResult(recommendation_id="rec1", action_type="dispatch",
                                 title="Dispatch vehicle", priority="high",
                                 target_ids=["b1"], evidence=["overflow:b1"])
        self.assertEqual(r.priority, Level.HIGH)
        with self.assertRaises(ValidationError):
            RecommendationResult(recommendation_id="rec1", action_type="dispatch",
                                 title="", priority="high")

    def test_result_envelope(self):
        env = ResultEnvelope[PriorityResult](
            request_id="req-1", model_version="rules-v1", generated_at=NOW,
            data=PriorityResult(item_id="b1", item_type="bin", score=90, rank=1))
        again = ResultEnvelope[PriorityResult].model_validate_json(env.model_dump_json())
        self.assertEqual(env, again)
        with self.assertRaises(ValidationError):
            ResultEnvelope[PriorityResult](request_id="r", generated_at="2025-01-01T00:00:00",
                                           data=env.data)


class TestSerialisationRoundTrip(unittest.TestCase):
    def test_output_round_trips(self):
        samples = [
            ClassificationResult(label="plastic", confidence=0.9, model_name="m",
                                 mapping_version="v1",
                                 detections=[Detection(raw_label="plastic", mapped_label="plastic",
                                                       confidence=0.9)]),
            OverflowPredictionResult(bin_id="b1", overflow_probability=0.3, horizon_hours=4,
                                     risk_level="low", hours_to_full=9.5),
            WasteForecastResult(ward_id="w1", points=[ForecastPoint(timestamp=TS, predicted_kg=5)]),
            SlaRiskResult(request_id="r1", breach_probability=0.2, risk_level="low"),
            PriorityResult(item_id="r1", item_type="request", score=10, rank=3),
            RouteOptimizationResult(routes=[Route(vehicle_id="v1", stops=[], distance_km=0,
                                                  duration_min=0)]),
            AnomalyResult(entity_id="b1", entity_type="bin", is_anomaly=False, score=0.1,
                          detected_at=TS),
            RecommendationResult(recommendation_id="x", action_type="a", title="t", priority="low"),
        ]
        for s in samples:
            with self.subTest(type(s).__name__):
                self.assertEqual(type(s).model_validate_json(s.model_dump_json()), s)
                self.assertEqual(type(s).model_validate(s.model_dump(mode="json")), s)


class TestMockDataMatchesContracts(unittest.TestCase):
    """The Step 2A mock JSON must validate against these schemas."""

    MODELS = {
        Resource.BINS: Bin,
        Resource.FILL_HISTORY: FillReading,
        Resource.WASTE_REQUESTS: WasteRequest,
        Resource.VEHICLES: Vehicle,
        Resource.FACILITIES: Facility,
        Resource.COLLECTION_HISTORY: CollectionRecord,
        Resource.SLA_HISTORY: SlaRecord,
        Resource.DUMPING_EVENTS: DumpingEvent,
    }

    def test_every_mock_record_validates_and_round_trips(self):
        provider = LocalProvider()
        for resource, model in self.MODELS.items():
            records = provider.fetch(resource)
            self.assertTrue(records, resource.name)
            for rec in records:
                with self.subTest(resource.name):
                    obj = model.model_validate(rec)
                    self.assertEqual(model.model_validate_json(obj.model_dump_json()), obj)

    def test_every_resource_has_a_contract(self):
        self.assertEqual(set(self.MODELS), set(Resource))


if __name__ == "__main__":
    unittest.main()
