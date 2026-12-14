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

# 🗂️ Repository Layout

| Folder | What it is |
|---|---|
| `frontend/` | React 19 + TypeScript + Vite app: intro simulation, Citizen portal, Admin control room, Driver terminal |
| `backend/` | Express REST API (`/api/requests`, `/api/vehicles`, `/api/drivers`, `/api/facilities`, `/api/locations`) with JSON-file storage |
| `safaisaathi_ai_Master/` | Python AI/ML service: priority engine, OR-Tools routing, XGBoost overflow prediction, YOLO waste classification, exposed as a FastAPI `/ml/*` API |
| `docs/` | Tech-stack and pitch guide |

# 🚀 Running Locally

Start the three services in separate terminals.

**1. Backend (port 5001)**
```bash
cd backend
npm install
cp .env.example .env
npm run dev
```

**2. ML service (port 8000)**
```bash
cd safaisaathi_ai_Master
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn safaisaathi_ai.api.app:app --app-dir src --port 8000 --reload
```
API docs: http://localhost:8000/docs. See `safaisaathi_ai_Master/README.md` for details (YOLO weights are not stored in git).

**3. Frontend (port 5173)**
```bash
cd frontend
npm install
npm run dev
```
Open http://localhost:5173. To use other URLs, copy `frontend/.env.example` to `frontend/.env.local` and edit it.

### How the pieces connect
- All portals read and write pickup requests through the backend (`/api/requests`), polling every 3 s, so the Citizen, Admin and Driver views stay in sync across tabs and devices. If the backend is down, the app keeps working locally and syncs when it comes back.
- New and open requests are scored by the ML priority engine (`/ml/priority`). The admin request cards show the 0–100 score and the reasons behind it.
- **Optimize Fleet** in the Admin hub uses OR-Tools (`/ml/route-optimize`) to decide which truck serves which request and in what order. If the ML service is not running, it falls back to the built-in TypeScript heuristic, and the Fleet Utilization panel shows which solver produced the plan.

### Tests
```bash
cd safaisaathi_ai_Master && .venv/bin/python -m pytest -q   # AI engines + ML API
cd frontend && npx tsc -b                                    # type-check
```
