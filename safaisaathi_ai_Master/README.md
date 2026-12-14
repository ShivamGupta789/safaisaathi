# ♻️ SafaiSaathi

## Intelligent Waste Collection Optimizer & Management Platform

SafaiSaathi is an intelligent waste collection platform that helps municipalities and collection teams **detect, prioritize, and efficiently collect waste**.

The MVP combines citizen waste pickup requests, simulated smart-bin telemetry, explainable priority scoring, GIS-based visualization, and route optimization into one operational workflow.

> **Citizen / Smart Bin → Waste Request → Priority → Route Optimization → Collection → Verification → Analytics**

---

## 🚨 Problem

Traditional waste collection systems often rely on fixed schedules or manually reported complaints.

This can result in:

- Overflowing waste bins
- Delayed pickup requests
- Inefficient collection routes
- Unnecessary vehicle travel
- Poor visibility into waste collection operations
- Difficulty prioritizing urgent requests

SafaiSaathi addresses this by creating a **dynamic, priority-aware waste collection system**.

---

# 💡 Solution

SafaiSaathi collects waste information from two primary sources:

### 👤 Citizen Requests
Citizens can report waste and request pickups by providing:

- Location
- Waste type
- Estimated quantity
- Urgency
- Optional image
- Description

### 🗑️ Smart-Bin Telemetry

For the MVP, physical IoT hardware is replaced with a **simulated IoT layer**.

The simulator generates realistic sensor telemetry such as:

- Bin fill level
- Temperature
- Battery level
- Location
- Timestamp
- Bin ID

This follows the project's planned architecture, where simulated IoT/GPS data can be used during development before physical hardware is deployed. 

---

# 🎯 MVP Objectives

The MVP focuses on proving the core operational loop:

1. Receive waste pickup requests
2. Simulate smart-bin sensor data
3. Detect bins requiring collection
4. Calculate pickup priority
5. Display requests and bins on a map
6. Assign available collection vehicles
7. Generate an optimized collection route
8. Allow collection teams to complete pickups
9. Update the dashboard and collection status

---

# 🔄 End-to-End Workflow

```text
             ┌──────────────────┐
             │ Citizen Request  │
             └────────┬─────────┘
                      │
                      │
             ┌────────▼─────────┐
             │ Smart Bin        │
             │ IoT Simulator    │
             └────────┬─────────┘
                      │
                      ▼
             ┌──────────────────┐
             │ Waste Request /  │
             │ Bin Telemetry    │
             └────────┬─────────┘
                      │
                      ▼
             ┌──────────────────┐
             │ Priority Engine  │
             └────────┬─────────┘
                      │
                      ▼
             ┌──────────────────┐
             │ Vehicle          │
             │ Assignment       │
             └────────┬─────────┘
                      │
                      ▼
             ┌──────────────────┐
             │ Route Optimizer  │
             └────────┬─────────┘
                      │
                      ▼
             ┌──────────────────┐
             │ Collection Team  │
             └────────┬─────────┘
                      │
                      ▼
             ┌──────────────────┐
             │ Collection       │
             │ Completed        │
             └────────┬─────────┘
                      │
                      ▼
             ┌──────────────────┐
             │ Analytics        │
             └──────────────────┘
```

---

# 🧠 SafaiSaathi AI & Machine Learning Engine

Standalone Python AI/ML + optimization subsystem for SafaiSaathi.
Owns: waste classification, prediction, priority, routing, dynamic re-routing, anomaly detection,
simulation, recommendations, and the AI Operations Copilot.

## Setup
Python 3.10–3.12 recommended (some ML wheels lag behind the newest Python).
```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```
`ultralytics` pulls in PyTorch (large). Without it, or without the YOLO weights in
`models_store/pretrained/yolov8n-waste-12cls-best.pt` (not stored in git), classification
falls back to a **mock** classifier and the API says so in its warnings.
Check which one is running with `GET /health` (`engines.classification.mock`). The citizen
form uses the classifier to suggest a waste category from the uploaded photo; with the mock
it makes no suggestion and tells the citizen so.

## Running the ML API
```bash
.venv/bin/uvicorn safaisaathi_ai.api.app:app --app-dir src --port 8000 --reload
```
Interactive docs: http://localhost:8000/docs

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Engine status (which classifier backend is active, model versions) |
| POST | `/ml/priority` | Explainable 0–100 priority score + level for requests and bins |
| POST | `/ml/route-optimize` | OR-Tools capacitated multi-vehicle routing (CVRP) |
| POST | `/ml/predict-overflow` | XGBoost hours-to-overflow for one bin (synthetic baseline) |
| POST | `/ml/classify-waste` | Waste classification for an uploaded image (multipart `file`) |
| POST | `/ml/classify-waste/base64` | Same, for `{"image": "<base64 or data: URL>"}` |

Every response uses the shared envelope: `{request_id, model_version, generated_at, data, warnings}`.
CORS allows `http://localhost:5173` by default; override with `ML_CORS_ORIGINS` (comma-separated).

## Running Tests
Run the complete test suite:
```bash
python -m pytest -v
```

## Layout
- `configs/`: YAML configuration (priority weighting, YOLO class mapping)
- `contracts/`: Pydantic request/response contract definitions (`src/safaisaathi_ai/contracts/`)
- `data/`: Mock data, images, and datasets (`data/mock/`)
- `models_store/`:
  - `models_store/pretrained/`: Pretrained YOLOv8n waste classification model
  - `models_store/trained/`: Trained XGBoost overflow prediction model
- `src/safaisaathi_ai/`: Core implementation modules:
  - `classification/`: YOLOv8 waste classification, image preprocessing, and category mapping
  - `prediction/overflow/`: XGBoost hours-to-overflow prediction, feature engineering, and dataset generation
  - `priority/`: Configurable multi-factor Dynamic Priority Engine
  - `routing/`: OR-Tools route optimization and event-driven dynamic re-routing
  - `data_providers/`: Local and HTTP data provider abstraction
- `tests/`: Comprehensive test suite across all subsystems
- `scripts/`: Training and utility scripts
- `docs/`: Technical specifications for each subsystem

## Features Included in Master
1. **Overflow Prediction**: XGBoost regression model for estimating hours to bin overflow with temporal and trend feature extraction (`src/safaisaathi_ai/prediction/overflow/`).
2. **OR-Tools Route Optimization**: Capacitated multi-vehicle route optimization (CVRP) with duration caps, disjunctions, and matrix generation (`src/safaisaathi_ai/routing/optimizer.py`).
3. **YOLO Waste Classification**: Single-image and multi-object waste detection and classification with confidence thresholds and category mapping (`src/safaisaathi_ai/classification/`).
4. **Dynamic Re-routing**: Resilient re-routing engine triggered by road blockages, vehicle breakdowns, capacity shifts, emergency pickups, and vehicle deviations (`src/safaisaathi_ai/routing/rerouter.py`).
5. **Dynamic Priority Engine**: Deterministic multi-factor scoring engine evaluating fill percentages, SLA urgencies, waste types, and critical zones (`src/safaisaathi_ai/priority/`).
6. **DataProvider**: Unified data abstraction layer supporting local mock datasets and remote HTTP backends (`src/safaisaathi_ai/data_providers/`).
7. **Pydantic Contracts**: Full type contracts and result envelopes for integration across services (`src/safaisaathi_ai/contracts/`).
