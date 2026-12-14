"""HTTP-level tests for the FastAPI ML service (safaisaathi_ai.api)."""
import base64
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from safaisaathi_ai.api import create_app  # noqa: E402
from safaisaathi_ai.routing import load_mock_routing_request  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MOCK = ROOT / "data" / "mock"
NOW = datetime(2025, 1, 1, 12, 0, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app())


def _request(rid, category="organic", severity="high", hours_ago=30, status="open"):
    return {
        "request_id": rid,
        "location": {"lat": 19.07, "lng": 72.88},
        "category": category,
        "severity": severity,
        "status": status,
        "created_at": (NOW - timedelta(hours=hours_ago)).isoformat(),
    }


def test_health_reports_every_engine(client):
    body = client.get("/health").json()
    assert body["status"] == "healthy"
    assert set(body["engines"]) == {"priority", "routing", "overflow", "classification"}
    assert body["engines"]["overflow"]["ready"] is True


def test_priority_ranks_and_explains(client):
    payload = {
        "as_of": NOW.isoformat(),
        "requests": [
            {"request": _request("low", category="paper", severity="low", hours_ago=1),
             "zone_type": "park"},
            {"request": _request("urgent", hours_ago=40), "zone_type": "hospital"},
            {"request": _request("hazard", category="mixed", severity="medium", hours_ago=10),
             "waste_class": "e-waste", "hazard_flag": True, "zone_type": "school"},
        ],
    }
    res = client.post("/ml/priority", json=payload)
    assert res.status_code == 200, res.text
    env = res.json()
    ranked = env["data"]["ranked"]
    assert [r["rank"] for r in ranked] == [1, 2, 3]
    assert ranked[0]["item_id"] == "urgent"
    assert ranked[-1]["item_id"] == "low"
    scores = [r["score"] for r in ranked]
    assert scores == sorted(scores, reverse=True)
    for r in ranked:
        assert 0 <= r["score"] <= 100
        assert r["priority_level"] in {"low", "medium", "high", "critical"}
        assert r["reasons"], "every scored item carries an explanation"
        assert r["contributions"]
    assert env["model_version"].startswith("priority-config-")


def test_priority_reports_closed_requests_as_unscored(client):
    payload = {"as_of": NOW.isoformat(),
               "requests": [{"request": _request("done", status="closed")}]}
    env = client.post("/ml/priority", json=payload).json()
    assert env["data"]["ranked"] == []
    assert env["data"]["unscored"][0]["item_id"] == "done"
    assert env["warnings"]


def test_priority_rejects_empty_and_naive_datetimes(client):
    assert client.post("/ml/priority", json={}).status_code == 422
    bad = _request("x")
    bad["created_at"] = "2025-01-01T09:00:00"  # no timezone
    assert client.post("/ml/priority", json={"requests": [{"request": bad}]}).status_code == 422


def test_route_optimize_respects_capacity(client):
    req = load_mock_routing_request(MOCK, start_time=NOW)
    res = client.post("/ml/route-optimize", json=json.loads(req.model_dump_json()))
    assert res.status_code == 200, res.text
    data = res.json()["data"]
    capacity = {v.vehicle_id: v.capacity_kg for v in req.vehicles}
    demand = {s.stop_id: s.demand_kg for s in req.stops}
    served = []
    for route in data["routes"]:
        load = sum(demand[s["stop_id"]] for s in route["stops"] if s["stop_id"] in demand)
        assert load <= capacity[route["vehicle_id"]] + 1e-6
        served += [s["stop_id"] for s in route["stops"] if s["stop_id"] in demand]
    assert sorted(served + data["dropped_stop_ids"]) == sorted(demand)


def test_route_optimize_rejects_bad_input(client):
    assert client.post("/ml/route-optimize", json={"vehicles": []}).status_code == 422


def test_predict_overflow(client):
    history = [{"timestamp": (NOW - timedelta(hours=h)).isoformat(), "fill_pct": 80 - 4 * h}
               for h in (6, 4, 2, 1)]
    payload = {"bin_id": "bin_1", "timestamp": NOW.isoformat(), "fill_pct": 82,
               "history": history, "waste_type": "organic", "temperature_c": 31}
    res = client.post("/ml/predict-overflow", json=payload)
    assert res.status_code == 200, res.text
    env = res.json()
    assert env["data"]["bin_id"] == "bin_1"
    assert env["data"]["hours_to_full"] >= 0
    assert env["data"]["risk_level"] in {"low", "medium", "high"}
    assert any("SYNTHETIC" in w.upper() for w in env["warnings"])


def test_predict_overflow_without_history_is_a_client_error(client):
    payload = {"bin_id": "bin_1", "timestamp": NOW.isoformat(), "fill_pct": 50,
               "history": [], "waste_type": "organic"}
    assert client.post("/ml/predict-overflow", json=payload).status_code == 422


def test_classify_upload_and_base64(client):
    raw = (MOCK / "images" / "mock_plastic.jpg").read_bytes()
    res = client.post("/ml/classify-waste", files={"file": ("p.jpg", raw, "image/jpeg")})
    assert res.status_code == 200, res.text
    assert res.json()["data"]["label"] in {
        "plastic", "paper", "glass", "metal", "organic", "e-waste", "mixed"}

    data_url = "data:image/jpeg;base64," + base64.b64encode(raw).decode()
    res2 = client.post("/ml/classify-waste/base64", json={"image": data_url})
    assert res2.status_code == 200, res2.text
    assert res2.json()["data"]["label"] == res.json()["data"]["label"]


def test_classify_rejects_bad_images(client):
    empty = client.post("/ml/classify-waste", files={"file": ("e.jpg", b"", "image/jpeg")})
    assert empty.status_code == 422
    corrupt = (MOCK / "images" / "corrupt_image.jpg").read_bytes()
    res = client.post("/ml/classify-waste", files={"file": ("c.jpg", corrupt, "image/jpeg")})
    assert res.status_code == 422
    assert client.post("/ml/classify-waste/base64", json={"image": "%%%"}).status_code == 422
