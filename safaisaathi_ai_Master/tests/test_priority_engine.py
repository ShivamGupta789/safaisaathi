"""Tests for the Dynamic Priority Engine (spec v1.1). unittest style: runs under pytest too."""
import copy
import random
import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml
from pydantic import ValidationError

from safaisaathi_ai.contracts import (
    Bin, CollectionRecord, FillReading, LatLng, Level, OverflowPredictionResult,
    PriorityLevel, PriorityResult, SlaRiskResult, WasteClass, WasteRequest,
)
from safaisaathi_ai.data_providers import LocalProvider
from safaisaathi_ai.priority import (
    BinPriorityInput, PriorityConfig, PriorityConfigError, PriorityEngine,
    RequestPriorityInput, ScoredItem, UnscoredItem, interpolate, load_priority_config,
)
from safaisaathi_ai.priority import engine as engine_module

AS_OF = datetime(2025, 1, 2, 12, 0, tzinfo=timezone.utc)
LOC = LatLng(lat=20.0, lng=77.0)
CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "priority.yaml"


# ---------------------------------------------------------------- helpers
def mk_bin(bin_id="b1", capacity_l=240.0, zone="residential", bin_type=None):
    return Bin(bin_id=bin_id, location=LOC, capacity_l=capacity_l, zone_type=zone,
               bin_type=bin_type)


def rd(bin_id, hours_ago, pct):
    return FillReading(bin_id=bin_id, timestamp=AS_OF - timedelta(hours=hours_ago), fill_pct=pct)


def col(bin_id, hours_ago):
    return CollectionRecord(bin_id=bin_id, collected_at=AS_OF - timedelta(hours=hours_ago),
                            kg_collected=100.0)


def example_bin(bin_id="b1"):
    """Spec worked example: fill 92%, 3%/h, 40 h since collection, 240 L, mixed, residential."""
    return BinPriorityInput(
        bin=mk_bin(bin_id),
        fill_readings=[rd(bin_id, 3, 83), rd(bin_id, 0, 92)],
        collections=[col(bin_id, 40)],
        waste_class=WasteClass.MIXED,
    )


def simple_bin(fill, *, bin_id="b1", capacity_l=240.0, zone="park",
               waste_class=WasteClass.PLASTIC, hazard_flag=False, bin_type=None):
    """One fresh reading, no collection history: fill + quantity + type + location = 50."""
    return BinPriorityInput(
        bin=mk_bin(bin_id, capacity_l=capacity_l, zone=zone, bin_type=bin_type),
        fill_readings=[rd(bin_id, 0, fill)], waste_class=waste_class, hazard_flag=hazard_flag)


def sla(request_id="r1", p=0.8, hours_remaining=4.0):
    return SlaRiskResult(request_id=request_id, breach_probability=p, risk_level=Level.HIGH,
                         hours_remaining=hours_remaining)


def mk_request(request_id="r1", hours_open=30, category="missed_pickup", severity="high",
               status="open"):
    return WasteRequest(request_id=request_id, location=LOC, category=category,
                        severity=severity, status=status,
                        created_at=AS_OF - timedelta(hours=hours_open))


def example_request(request_id="r1"):
    """Spec worked example: open 30 h, breach 0.8, severity high, mixed, market zone."""
    return RequestPriorityInput(request=mk_request(request_id), sla_risk=sla(request_id),
                                zone_type="market")


def custom_engine(mutate):
    with open(CONFIG_PATH, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    mutate(data)
    return PriorityEngine(PriorityConfig.from_dict(data))


class Base(unittest.TestCase):
    engine = PriorityEngine()

    def bin(self, inp, as_of=AS_OF):
        res = self.engine.score_bin(inp, as_of)
        return res

    def req(self, inp, as_of=AS_OF):
        return self.engine.score_request(inp, as_of)


# ------------------------------------------------------------ contract change
class TestContractChange(unittest.TestCase):
    def test_priority_level_enum(self):
        self.assertEqual([m.value for m in PriorityLevel], ["critical", "high", "medium", "low"])

    def test_priority_result_level_is_optional_and_validated(self):
        r = PriorityResult(item_id="b1", item_type="bin", score=50, rank=1)
        self.assertIsNone(r.priority_level)
        r = PriorityResult(item_id="b1", item_type="bin", score=50, rank=1,
                           priority_level="critical")
        self.assertEqual(r.priority_level, PriorityLevel.CRITICAL)
        with self.assertRaises(ValidationError):
            PriorityResult(item_id="b1", item_type="bin", score=50, rank=1,
                           priority_level="urgent")


# ------------------------------------------------------------------- config
class TestConfig(unittest.TestCase):
    def test_default_config_loads_and_weights_sum_to_100(self):
        cfg = load_priority_config()
        self.assertEqual(cfg.version, "1.1")
        self.assertEqual(sum(cfg.weights("bin").values()), 100)
        self.assertEqual(sum(cfg.weights("request").values()), 100)
        self.assertEqual(cfg.level_thresholds(), (80.0, 60.0, 35.0))
        self.assertEqual(cfg.min_available_weight, 50)

    def test_bad_configs_are_rejected(self):
        with open(CONFIG_PATH, encoding="utf-8") as fh:
            good = yaml.safe_load(fh)
        bad = copy.deepcopy(good)
        bad["weights"]["bin"]["fill_level"] = 30
        with self.assertRaises(PriorityConfigError):
            PriorityConfig.from_dict(bad)
        bad = copy.deepcopy(good)
        bad["levels"]["high"] = 90
        with self.assertRaises(PriorityConfigError):
            PriorityConfig.from_dict(bad)
        bad = copy.deepcopy(good)
        bad["curves"]["fill_level_pct"] = [[60, 0.4], [30, 0.0]]
        with self.assertRaises(PriorityConfigError):
            PriorityConfig.from_dict(bad)
        bad = copy.deepcopy(good)
        del bad["safety_floors"]
        with self.assertRaises(PriorityConfigError):
            PriorityConfig.from_dict(bad)

    def test_missing_file_raises(self):
        with self.assertRaises(PriorityConfigError):
            load_priority_config("/nonexistent/priority.yaml")

    def test_values_come_from_yaml_not_code(self):
        # Changing the YAML values changes the result (weights, floor score).
        e = custom_engine(lambda d: d["safety_floors"]["bin_full"].update(min_score=90))
        res = e.score_bin(simple_bin(96), AS_OF)
        self.assertEqual(res.score, 90.0)
        e = custom_engine(lambda d: d["weights"]["bin"].update(fill_level=15, location_risk=17))
        self.assertNotEqual(e.score_bin(example_bin(), AS_OF).score,
                            PriorityEngine().score_bin(example_bin(), AS_OF).score)


# ------------------------------------------------- 1-3 curve interpolation
class TestInterpolation(unittest.TestCase):
    cfg = load_priority_config()

    def test_generic_interpolation_and_clamping(self):
        pts = [[0, 0.0], [10, 1.0]]
        self.assertAlmostEqual(interpolate(pts, 5), 0.5)
        self.assertEqual(interpolate(pts, -3), 0.0)
        self.assertEqual(interpolate(pts, 99), 1.0)
        with self.assertRaises(ValueError):
            interpolate([], 1)

    def test_fill_level_curve(self):
        c = self.cfg.curve("fill_level_pct")
        for x, y in [(0, 0.0), (30, 0.0), (45, 0.2), (60, 0.4), (70, 0.575), (80, 0.75),
                     (90, 0.9), (95, 0.95), (100, 1.0)]:
            self.assertAlmostEqual(interpolate(c, x), y, places=9, msg=f"x={x}")

    def test_fill_rate_curve(self):
        c = self.cfg.curve("fill_rate_pct_per_hour")
        self.assertEqual(interpolate(c, -1), 0.0)
        self.assertEqual(interpolate(c, 0), 0.0)
        self.assertAlmostEqual(interpolate(c, 1), 0.25)
        self.assertAlmostEqual(interpolate(c, 2), 0.5)
        self.assertAlmostEqual(interpolate(c, 3), 0.5 + 0.5 / 3)   # 0.667, not 0.70
        self.assertAlmostEqual(interpolate(c, 5), 1.0)
        self.assertEqual(interpolate(c, 9), 1.0)

    def test_waiting_time_curves(self):
        b = self.cfg.curve("waiting_hours_bin")
        for x, y in [(0, 0.0), (12, 0.2), (24, 0.5), (40, 0.7), (48, 0.8), (72, 1.0), (200, 1.0)]:
            self.assertAlmostEqual(interpolate(b, x), y, places=9, msg=f"bin x={x}")
        r = self.cfg.curve("waiting_hours_request")
        for x, y in [(0, 0.0), (3, 0.125), (6, 0.25), (24, 0.6), (30, 0.7), (48, 1.0), (90, 1.0)]:
            self.assertAlmostEqual(interpolate(r, x), y, places=9, msg=f"req x={x}")


# ----------------------------------------------- engine-level factor checks
class TestBinFactors(Base):
    def test_fill_level_contribution(self):
        res = self.bin(simple_bin(70))
        self.assertEqual(res.available_weight, 50)
        self.assertAlmostEqual(res.contributions["fill_level"], 100 * 25 * 0.575 / 50)

    def test_fill_rate_is_computed_from_readings(self):
        res = self.bin(example_bin())          # 83 -> 92 over 3 h = 3 %/h
        self.assertAlmostEqual(res.contributions["fill_rate"], 100 * 15 * (0.5 + 0.5 / 3) / 80)
        self.assertIn("Fill rate 3.0%/h", res.reasons[2])

    def test_negative_fill_rate_scores_zero(self):
        inp = replace(example_bin(), fill_readings=[rd("b1", 3, 95), rd("b1", 0, 92)])
        self.assertEqual(self.bin(inp).contributions["fill_rate"], 0.0)

    def test_single_reading_or_old_readings_give_no_fill_rate(self):
        res = self.bin(replace(example_bin(), fill_readings=[rd("b1", 0, 92)]))
        self.assertIn("fill_rate", res.missing_factors)
        # a second reading outside the 6 h window does not count
        res = self.bin(replace(example_bin(), fill_readings=[rd("b1", 8, 60), rd("b1", 0, 92)]))
        self.assertIn("fill_rate", res.missing_factors)

    def test_waiting_time_uses_latest_collection(self):
        inp = replace(example_bin(), collections=[col("b1", 100), col("b1", 40), col("b1", 70)])
        self.assertAlmostEqual(self.bin(inp).contributions["waiting_time"], 100 * 15 * 0.7 / 80)

    def test_no_collection_means_waiting_time_missing(self):
        res = self.bin(replace(example_bin(), collections=[]))
        self.assertIn("waiting_time", res.missing_factors)

    def test_quantity_calculation(self):
        res = self.bin(example_bin())           # 92% of 240 L x 0.2 kg/L = 44.16 kg
        sub = 0.3 + 0.4 * (44.16 - 20) / 40
        self.assertAlmostEqual(res.contributions["quantity"], 100 * 10 * sub / 80)
        self.assertIn("Quantity ≈44 kg", res.reasons[3])

    def test_quantity_missing_without_capacity(self):
        inp = replace(example_bin(), bin=mk_bin(capacity_l=None))
        self.assertIn("quantity", self.bin(inp).missing_factors)

    def test_waste_type_scores(self):
        for cls, score in [(WasteClass.E_WASTE, 1.0), (WasteClass.ORGANIC, 0.8),
                           (WasteClass.MIXED, 0.5), (WasteClass.GLASS, 0.4),
                           (WasteClass.PLASTIC, 0.4), (WasteClass.METAL, 0.3),
                           (WasteClass.PAPER, 0.3)]:
            res = self.bin(replace(example_bin(), waste_class=cls))
            self.assertAlmostEqual(res.contributions["waste_type"], 100 * 8 * score / 80,
                                   msg=cls.value)

    def test_waste_type_vocabulary_mapping_from_bin_type(self):
        def pts(bin_type):
            inp = replace(example_bin(), bin=mk_bin(bin_type=bin_type), waste_class=None)
            return self.bin(inp)
        self.assertAlmostEqual(pts("Battery").contributions["waste_type"], 100 * 8 * 1.0 / 80)
        self.assertAlmostEqual(pts("cardboard").contributions["waste_type"], 100 * 8 * 0.3 / 80)
        self.assertAlmostEqual(pts(" Compost ").contributions["waste_type"], 100 * 8 * 0.8 / 80)
        # mock bin_type values describe the bin, not the waste -> unmapped -> missing
        self.assertIn("waste_type", pts("community").missing_factors)
        self.assertIn("waste_type", pts(None).missing_factors)

    def test_explicit_class_beats_vocabulary(self):
        inp = replace(example_bin(), bin=mk_bin(bin_type="battery"), waste_class=WasteClass.PAPER)
        self.assertAlmostEqual(self.bin(inp).contributions["waste_type"], 100 * 8 * 0.3 / 80)

    def test_location_risk_mapping(self):
        for zone, score in [("hospital", 1.0), ("market", 0.9), ("school", 0.8),
                            ("commercial", 0.7), ("residential", 0.6), ("industrial", 0.4),
                            ("park", 0.3), ("  Market ", 0.9)]:
            inp = replace(example_bin(), bin=mk_bin(zone=zone))
            self.assertAlmostEqual(self.bin(inp).contributions["location_risk"],
                                   100 * 7 * score / 80, msg=zone)

    def test_unknown_or_absent_zone_is_missing(self):
        for zone in ("swamp", None):
            inp = replace(example_bin(), bin=mk_bin(zone=zone))
            self.assertIn("location_risk", self.bin(inp).missing_factors)


# ------------------------------------------------ 7-11 missing data rules
class TestMissingData(Base):
    def test_missing_overflow_risk_renormalises_over_80(self):
        res = self.bin(example_bin())
        self.assertEqual(res.missing_factors, ["overflow_risk"])
        self.assertEqual(res.available_weight, 80)
        self.assertEqual(res.score, 71.4)      # 57.116 / 80 * 100
        self.assertAlmostEqual(sum(res.contributions.values()), 71.395, places=6)

    def test_overflow_risk_is_used_when_present(self):
        ov = OverflowPredictionResult(bin_id="b1", overflow_probability=0.5, horizon_hours=6,
                                      risk_level=Level.MEDIUM)
        res = self.bin(replace(example_bin(), overflow=ov))
        self.assertEqual(res.available_weight, 100)
        self.assertEqual(res.missing_factors, [])
        self.assertAlmostEqual(res.contributions["overflow_risk"], 10.0)
        self.assertEqual(res.score, 67.1)      # 57.116 + 20 x 0.5

    def test_overflow_for_another_bin_is_rejected(self):
        ov = OverflowPredictionResult(bin_id="other", overflow_probability=0.5, horizon_hours=6,
                                      risk_level=Level.MEDIUM)
        with self.assertRaises(ValueError):
            self.bin(replace(example_bin(), overflow=ov))

    def test_renormalisation_changes_weights_not_sub_scores(self):
        # Drop zone: available 73. Score = (57.116 - 4.2) / 73 x 100
        res = self.bin(replace(example_bin(), bin=mk_bin(zone=None)))
        self.assertEqual(res.available_weight, 73)
        self.assertAlmostEqual(res.score, round((57.116 - 4.2) / 73 * 100, 1), places=6)

    def test_stale_fill_reading_is_dropped(self):
        ov = OverflowPredictionResult(bin_id="b1", overflow_probability=1.0, horizon_hours=6,
                                      risk_level=Level.HIGH)
        inp = replace(example_bin(), fill_readings=[rd("b1", 7, 90)], overflow=ov)
        res = self.bin(inp)
        self.assertEqual(set(res.missing_factors), {"fill_level", "fill_rate", "quantity"})
        self.assertEqual(res.available_weight, 50)    # overflow 20 + wait 15 + type 8 + zone 7

    def test_reading_exactly_at_stale_limit_is_fresh(self):
        res = self.bin(replace(example_bin(), fill_readings=[rd("b1", 6, 90)]))
        self.assertNotIn("fill_level", res.missing_factors)

    def test_future_and_foreign_readings_are_ignored(self):
        inp = replace(example_bin(), fill_readings=[
            rd("b1", 0, 92), rd("b1", -1, 100), rd("other", 0, 100)])
        res = self.bin(inp)
        self.assertAlmostEqual(res.contributions["fill_level"],
                               100 * 25 * 0.92 / res.available_weight)

    def test_coverage_below_50_is_not_scored(self):
        inp = BinPriorityInput(bin=mk_bin(capacity_l=None, zone=None),
                               fill_readings=[rd("b1", 0, 99)])
        res = self.bin(inp)                        # only fill level (25) available
        self.assertIsInstance(res, UnscoredItem)
        self.assertIn("below the minimum", res.reason)
        self.assertIn("overflow_risk", res.missing_factors)

    def test_coverage_of_exactly_50_is_scored(self):
        self.assertIsInstance(self.bin(simple_bin(80)), ScoredItem)   # 25+10+8+7 = 50

    def test_missing_anchor_is_not_scored(self):
        inp = BinPriorityInput(bin=mk_bin(), collections=[col("b1", 40)],
                               waste_class=WasteClass.MIXED)      # no fill, no overflow
        res = self.bin(inp)
        self.assertIsInstance(res, UnscoredItem)
        self.assertIn("anchor", res.reason)
        self.assertEqual(res.item_id, "b1")

    def test_overflow_alone_is_a_valid_anchor(self):
        ov = OverflowPredictionResult(bin_id="b1", overflow_probability=0.7, horizon_hours=6,
                                      risk_level=Level.HIGH)
        inp = BinPriorityInput(bin=mk_bin(), collections=[col("b1", 40)], overflow=ov,
                               waste_class=WasteClass.MIXED)      # 20+15+8+7 = 50
        self.assertIsInstance(self.bin(inp), ScoredItem)

    def test_request_missing_inputs(self):
        # no SLA, no zone, unknown severity, unmappable category -> only waiting time (25)
        inp = RequestPriorityInput(request=mk_request(category="weird", severity="??"))
        res = self.req(inp)
        self.assertIsInstance(res, UnscoredItem)
        self.assertIn("below the minimum", res.reason)

    def test_request_without_sla_or_zone_is_scored_on_remaining_factors(self):
        res = self.req(RequestPriorityInput(request=mk_request()))
        self.assertEqual(res.available_weight, 55)    # wait 25 + qty 15 + type 15
        self.assertEqual(set(res.missing_factors), {"sla_risk", "location_risk"})

    def test_request_anchor_rule_uses_config(self):
        e = custom_engine(lambda d: d["anchors"].update(request=["sla_risk"]))
        res = e.score_request(RequestPriorityInput(request=mk_request(), zone_type="market"), AS_OF)
        self.assertIsInstance(res, UnscoredItem)
        self.assertIn("anchor", res.reason)

    def test_closed_request_is_not_scored(self):
        res = self.req(RequestPriorityInput(request=mk_request(status="Resolved")))
        self.assertIsInstance(res, UnscoredItem)
        self.assertIn("closed", res.reason)

    def test_sla_result_for_another_request_is_rejected(self):
        with self.assertRaises(ValueError):
            self.req(RequestPriorityInput(request=mk_request("r1"), sla_risk=sla("other")))


# -------------------------------------------------------- 12-15 floors, levels
class TestFloorsAndLevels(Base):
    def test_bin_95_percent_floor(self):
        res = self.bin(simple_bin(96))   # raw 69.8 -> floor 80
        self.assertEqual(res.score, 80.0)
        self.assertEqual(res.priority_level, PriorityLevel.CRITICAL)
        self.assertTrue(res.floor_applied)
        self.assertIn("Safety rule: fill ≥ 95% → minimum score 80", res.reasons)

    def test_floor_boundary_is_inclusive_and_below_does_not_trigger(self):
        self.assertTrue(self.bin(simple_bin(95)).floor_applied)
        res = self.bin(simple_bin(94))
        self.assertFalse(res.floor_applied)
        self.assertLess(res.score, 80)

    def test_floor_never_lowers_a_score(self):
        res = self.bin(replace(example_bin(), fill_readings=[rd("b1", 3, 90), rd("b1", 0, 99)],
                               collections=[col("b1", 90)], waste_class=WasteClass.E_WASTE,
                               bin=mk_bin(zone="hospital")))
        self.assertGreaterEqual(res.score, 80)
        self.assertFalse(res.floor_applied)             # raw already above the floor
        self.assertFalse(any(r.startswith("Safety rule") for r in res.reasons))

    def test_request_sla_floor_by_probability(self):
        inp = RequestPriorityInput(request=mk_request(hours_open=1, severity="low"),
                                   sla_risk=sla(p=0.95), zone_type="park")
        res = self.req(inp)
        self.assertEqual(res.score, 80.0)
        self.assertEqual(res.priority_level, PriorityLevel.CRITICAL)
        self.assertIn("Safety rule: request past SLA or breach risk ≥ 90% → minimum score 80",
                      res.reasons)

    def test_request_sla_floor_when_already_past_sla(self):
        inp = RequestPriorityInput(request=mk_request(hours_open=1, severity="low"),
                                   sla_risk=sla(p=0.1, hours_remaining=-2), zone_type="park")
        self.assertEqual(self.req(inp).score, 80.0)
        inp = RequestPriorityInput(request=mk_request(hours_open=1, severity="low"),
                                   sla_risk=sla(p=0.1, hours_remaining=0), zone_type="park")
        self.assertEqual(self.req(inp).score, 80.0)

    def test_request_sla_floor_not_triggered_below_threshold(self):
        res = self.req(example_request())               # p=0.8, 4 h remaining
        self.assertFalse(res.floor_applied)

    def test_ewaste_floor(self):
        inp = simple_bin(75, capacity_l=100.0, waste_class=WasteClass.E_WASTE)
        res = self.bin(inp)       # raw 57.8 -> floor 60
        self.assertEqual(res.score, 60.0)
        self.assertEqual(res.priority_level, PriorityLevel.HIGH)
        self.assertTrue(res.floor_applied)
        self.assertIn("Safety rule: e-waste and fill ≥ 70% → minimum score 60", res.reasons)

    def test_ewaste_floor_needs_ewaste_and_fill_70(self):
        low = self.bin(simple_bin(65, capacity_l=100.0, waste_class=WasteClass.E_WASTE))
        self.assertFalse(low.floor_applied)
        other = self.bin(simple_bin(75, capacity_l=100.0, waste_class=WasteClass.PLASTIC))
        self.assertFalse(other.floor_applied)

    def test_ewaste_floor_via_bin_type_vocabulary(self):
        res = self.bin(simple_bin(75, capacity_l=100.0, waste_class=None, bin_type="battery"))
        self.assertTrue(res.floor_applied)

    def test_ewaste_floor_does_not_apply_to_requests(self):
        inp = RequestPriorityInput(request=mk_request(hours_open=1, severity="low"),
                                   hazard_flag=True, zone_type="park")
        self.assertFalse(self.req(inp).floor_applied)

    def test_level_thresholds(self):
        e = self.engine
        for score, level in [(0, "low"), (34.9, "low"), (35, "medium"), (59.9, "medium"),
                             (60, "high"), (79.9, "high"), (80, "critical"), (100, "critical")]:
            self.assertEqual(e._level(score), PriorityLevel(level), msg=str(score))

    def test_levels_end_to_end(self):
        self.assertEqual(self.bin(example_bin()).priority_level, PriorityLevel.HIGH)
        low = self.bin(simple_bin(20, waste_class=WasteClass.PAPER))
        self.assertEqual(low.score, 11.9)
        self.assertEqual(low.priority_level, PriorityLevel.LOW)

    def test_score_is_within_0_100(self):
        for fill in (0, 50, 100):
            s = self.bin(simple_bin(fill)).score
            self.assertTrue(0 <= s <= 100)


# --------------------------------------------------------- 16-18 explanations
class TestReasons(Base):
    def test_bin_reasons_match_spec_example(self):
        self.assertEqual(self.bin(example_bin()).reasons, [
            "Fill level 92% (+28.8 pts)",
            "Waiting time 40 h (+13.1 pts)",
            "Fill rate 3.0%/h (+12.5 pts)",
            "Quantity ≈44 kg (+6.8 pts)",
            "Based on 6 of 7 factors; missing: overflow risk",
        ])

    def test_request_reasons(self):
        res = self.req(example_request())
        self.assertEqual(res.reasons, [
            "SLA breach risk 80% (+24.0 pts)",
            "Waiting time 30 h (+17.5 pts)",
            "Severity high (+15.0 pts)",
            "Location: market zone (+13.5 pts)",
        ])

    def test_reason_points_add_up_to_score_without_floor(self):
        res = self.req(example_request())
        self.assertAlmostEqual(sum(res.contributions.values()), 77.5, places=9)
        self.assertEqual(res.score, 77.5)

    def test_at_most_four_factor_reasons(self):
        res = self.bin(example_bin())      # six factors are >= 5 pts
        factor_lines = [r for r in res.reasons if "pts)" in r]
        self.assertEqual(len(factor_lines), 4)
        self.assertFalse(any("Waste type" in r or "Location" in r for r in res.reasons))

    def test_reasons_sorted_largest_first(self):
        res = self.bin(example_bin())
        pts = [float(r.split("(")[1].split(" ")[0]) for r in res.reasons if "pts)" in r]
        self.assertEqual(pts, sorted(pts, reverse=True))

    def test_small_contributions_are_not_listed(self):
        res = self.bin(simple_bin(20, waste_class=WasteClass.PAPER))
        self.assertFalse(any(r.startswith("Fill level") for r in res.reasons))   # 0 pts
        self.assertFalse(any(r.startswith("Quantity") for r in res.reasons))     # 2.9 pts

    def test_coverage_reason_only_when_something_is_missing(self):
        ov = OverflowPredictionResult(bin_id="b1", overflow_probability=0.5, horizon_hours=6,
                                      risk_level=Level.MEDIUM)
        full = self.bin(replace(example_bin(), overflow=ov))
        self.assertFalse(any(r.startswith("Based on") for r in full.reasons))
        self.assertTrue(self.bin(example_bin()).reasons[-1].startswith("Based on 6 of 7"))

    def test_coverage_reason_lists_all_missing_factors(self):
        res = self.req(RequestPriorityInput(request=mk_request()))
        self.assertEqual(res.reasons[-1],
                         "Based on 3 of 5 factors; missing: SLA risk, location risk")

    def test_hazard_reason_text(self):
        res = self.bin(simple_bin(60, waste_class=None, hazard_flag=True))
        self.assertTrue(any(r.startswith("E-waste (hazardous) (+16.0 pts)") for r in res.reasons))

    def test_floor_line_comes_before_coverage_line(self):
        res = self.bin(simple_bin(96))
        self.assertTrue(res.reasons[-1].startswith("Based on"))
        self.assertTrue(res.reasons[-2].startswith("Safety rule"))


# --------------------------------------------------------------- hazard flag
class TestHazard(Base):
    def test_hazard_flag_forces_ewaste_class(self):
        a = self.bin(simple_bin(60, waste_class=WasteClass.PLASTIC, hazard_flag=True))
        b = self.bin(simple_bin(60, waste_class=WasteClass.E_WASTE))
        self.assertEqual(a.contributions["waste_type"], b.contributions["waste_type"])

    def test_hazard_flag_adds_no_score_beyond_ewaste(self):
        a = self.bin(simple_bin(75, capacity_l=100.0, waste_class=WasteClass.E_WASTE,
                                hazard_flag=True))
        b = self.bin(simple_bin(75, capacity_l=100.0, waste_class=WasteClass.E_WASTE))
        self.assertEqual(a.score, b.score)

    def test_hazard_flag_works_without_a_mappable_class(self):
        res = self.bin(simple_bin(60, waste_class=None, hazard_flag=True))
        self.assertNotIn("waste_type", res.missing_factors)

    def test_bin_contract_has_no_hazard_field(self):
        self.assertNotIn("hazard_flag", Bin.model_fields)


# ------------------------------------------------ 19-22 determinism, ranking, as_of
class TestDeterminismAndAsOf(Base):
    def test_same_input_same_output(self):
        self.assertEqual(self.bin(example_bin()), self.bin(example_bin()))
        self.assertEqual(self.req(example_request()), self.req(example_request()))

    def test_input_order_does_not_matter(self):
        readings = [rd("b1", h, 50 + h) for h in (0, 1, 2, 3, 4, 5)]
        cols = [col("b1", h) for h in (30, 40, 50)]
        base = replace(example_bin(), fill_readings=readings, collections=cols)
        expected = self.bin(base)
        rng = random.Random(1)
        for _ in range(5):
            r, c = readings[:], cols[:]
            rng.shuffle(r)
            rng.shuffle(c)
            self.assertEqual(self.bin(replace(base, fill_readings=r, collections=c)), expected)

    def test_as_of_must_be_timezone_aware(self):
        with self.assertRaises(ValueError):
            self.engine.score_bin(example_bin(), datetime(2025, 1, 2, 12, 0))
        with self.assertRaises(ValueError):
            self.engine.score_request(example_request(), datetime(2025, 1, 2, 12, 0))
        with self.assertRaises(ValueError):
            self.engine.rank_items([example_bin()], datetime(2025, 1, 2, 12, 0))

    def test_as_of_drives_waiting_time(self):
        later = AS_OF + timedelta(hours=10)
        now_res = self.req(example_request())                       # open 30 h
        later_res = self.engine.score_request(example_request(), later)   # open 40 h
        self.assertIn("Waiting time 30 h", now_res.reasons[1])
        self.assertIn("Waiting time 40 h", later_res.reasons[1])
        self.assertGreater(later_res.contributions["waiting_time"],
                           now_res.contributions["waiting_time"])

    def test_as_of_in_the_past_ignores_later_data(self):
        earlier = AS_OF - timedelta(hours=1)
        inp = replace(example_bin(), fill_readings=[rd("b1", 2, 60), rd("b1", 0, 99)])
        res = self.engine.score_bin(inp, earlier)     # the 99% reading is in the future
        self.assertAlmostEqual(res.contributions["fill_level"], 100 * 25 * 0.4 / res.available_weight)

    def test_engine_never_reads_the_clock(self):
        src = Path(engine_module.__file__).read_text(encoding="utf-8")
        for needle in ("now(", "utcnow", "time.time", "today(", "import random"):
            self.assertNotIn(needle, src)


class TestRanking(Base):
    def test_rank_order_and_numbering(self):
        items = [simple_bin(40, bin_id="low"), simple_bin(85, bin_id="mid"),
                 simple_bin(96, bin_id="top")]
        out = self.engine.rank_items(items, AS_OF)
        self.assertEqual([(r.item_id, r.rank) for r in out.ranked],
                         [("top", 1), ("mid", 2), ("low", 3)])
        scores = [r.score for r in out.ranked]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_ties_broken_by_item_id_ascending(self):
        items = [simple_bin(80, bin_id=i) for i in ("b3", "b1", "b2")]
        out = self.engine.rank_items(items, AS_OF)
        self.assertEqual(len({r.score for r in out.ranked}), 1)
        self.assertEqual([(r.item_id, r.rank) for r in out.ranked],
                         [("b1", 1), ("b2", 2), ("b3", 3)])

    def test_ranking_is_independent_of_input_order(self):
        items = [simple_bin(f, bin_id=f"b{i}") for i, f in enumerate((50, 80, 80, 96, 20))]
        first = self.engine.rank_items(items, AS_OF)
        for seed in range(4):
            shuffled = items[:]
            random.Random(seed).shuffle(shuffled)
            self.assertEqual(self.engine.rank_items(shuffled, AS_OF), first)

    def test_unscored_items_have_no_rank_and_are_reported(self):
        no_anchor = BinPriorityInput(bin=mk_bin("bad"), waste_class=WasteClass.MIXED)
        closed = RequestPriorityInput(request=mk_request("done", status="closed"))
        out = self.engine.rank_items([simple_bin(80, bin_id="ok"), no_anchor, closed], AS_OF)
        self.assertEqual([r.item_id for r in out.ranked], ["ok"])
        self.assertEqual(out.ranked[0].rank, 1)
        self.assertEqual({u.item_id for u in out.unscored}, {"bad", "done"})
        self.assertEqual(len(out.warnings), 2)
        self.assertTrue(all("not scored" in w for w in out.warnings))

    def test_empty_batch(self):
        out = self.engine.rank_items([], AS_OF)
        self.assertEqual((out.ranked, out.unscored), ([], []))

    def test_results_match_priority_result_schema(self):
        out = self.engine.rank_items([example_bin(), example_request()], AS_OF)
        for r in out.ranked:
            self.assertIsInstance(r, PriorityResult)
            self.assertIn(r.item_type, ("bin", "request"))
            self.assertTrue(0 <= r.score <= 100)
            self.assertIsInstance(r.priority_level, PriorityLevel)
            self.assertTrue(r.reasons)
        PriorityResult.model_validate(out.ranked[0].model_dump())

    def test_bins_and_requests_rank_together(self):
        out = self.engine.rank_items([example_bin(), example_request()], AS_OF)
        self.assertEqual([(r.item_id, r.item_type, r.score) for r in out.ranked],
                         [("r1", "request", 77.5), ("b1", "bin", 71.4)])

    def test_unsupported_input_type_raises(self):
        with self.assertRaises(TypeError):
            self.engine.rank_items(["not an input"], AS_OF)


# ------------------------------------------------- bin + request worked examples
class TestWorkedExamples(Base):
    def test_bin_example(self):
        res = self.bin(example_bin())
        self.assertEqual((res.item_id, res.item_type), ("b1", "bin"))
        self.assertEqual(res.score, 71.4)
        self.assertEqual(res.priority_level, PriorityLevel.HIGH)

    def test_request_example(self):
        res = self.req(example_request())
        self.assertEqual((res.item_id, res.item_type), ("r1", "request"))
        self.assertEqual(res.score, 77.5)
        self.assertEqual(res.priority_level, PriorityLevel.HIGH)
        self.assertEqual(res.missing_factors, [])


# ------------------------------------------------- integration with mock data
class TestWithMockData(Base):
    def test_mock_data_through_provider_and_contracts(self):
        p = LocalProvider()
        as_of = datetime(2025, 1, 1, 19, 0, tzinfo=timezone.utc)
        fills = [FillReading.model_validate(d) for d in p.get_fill_history()]
        cols = [CollectionRecord.model_validate(d) for d in p.get_collection_history()]
        items = [BinPriorityInput(bin=Bin.model_validate(d), fill_readings=fills, collections=cols)
                 for d in p.get_bins()]
        items += [RequestPriorityInput(request=WasteRequest.model_validate(d))
                  for d in p.get_waste_requests()]
        out = self.engine.rank_items(items, as_of)

        ranked = {r.item_id for r in out.ranked}
        unscored = {u.item_id: u for u in out.unscored}
        # bin_001: fresh reading (81% at 18:00); bin_002 / bin_003 readings are 7 h old
        self.assertIn("bin_001", ranked)
        self.assertEqual(set(unscored), {"bin_002", "bin_003", "req_003"})
        self.assertIn("closed", unscored["req_003"].reason)
        self.assertEqual({"req_001", "req_002"} - ranked, set())
        self.assertEqual([r.rank for r in out.ranked], list(range(1, len(out.ranked) + 1)))


if __name__ == "__main__":
    unittest.main()
