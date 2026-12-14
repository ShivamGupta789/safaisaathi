# Waste Image Classification: Specification & Architecture

Standalone waste detection and classification module for Person 4 of SafaiSaathi.
Code: `src/safaisaathi_ai/classification/`. Tests: `tests/test_waste_classification.py`.

## 1. Overview
The Waste Image Classification service provides single-image inference to detect and categorize discarded objects into SafaiSaathi's 7 canonical waste classes. It handles image preprocessing, raw YOLOv8 object detection, canonical class mapping, hazard flagging, multi-detection aggregation, and produces contract-compliant `ClassificationResult` outputs optionally wrapped in `ResultEnvelope`.

## 2. Canonical SafaiSaathi Waste Classes
1. `plastic` - plastic bottles, bags, wrappers, containers
2. `paper` - paper, cardboard, cartons, newspapers
3. `glass` - brown, green, and clear glass bottles and shards
4. `metal` - aluminum cans, tin, metallic debris
5. `organic` - biological waste, food waste, plant matter
6. `e-waste` - electronics, batteries, circuit boards (automatically sets `hazard_flag = True`)
7. `mixed` - mixed materials, general refuse, or diverse multi-detection compositions

## 3. Pretrained Model
- **Model Name:** `kendrickfff/waste-classification-yolov8-ken`
- **Source:** Hugging Face Hub (`https://huggingface.co/kendrickfff/waste-classification-yolov8-ken`)
- **Weights File:** `models_store/pretrained/yolov8n-waste-12cls-best.pt` (~48.8 MB)
- **Architecture:** Ultralytics YOLOv8 Nano (`task: detect`)
- **Raw Classes (12):** `battery`, `biological`, `brown-glass`, `cardboard`, `clothes`, `green-glass`, `metal`, `paper`, `plastic`, `shoes`, `trash`, `white-glass`

## 4. Class Mapping Architecture
Raw detector labels are mapped via `configs/class_maps/waste_yolo_map.yaml`:

| YOLO Raw Label | Mapped Canonical Class | Hazard Flag |
|---|---|---|
| `battery` | `e-waste` | **True** |
| `biological` | `organic` | False |
| `brown-glass` | `glass` | False |
| `green-glass` | `glass` | False |
| `white-glass` | `glass` | False |
| `cardboard` | `paper` | False |
| `paper` | `paper` | False |
| `metal` | `metal` | False |
| `plastic` | `plastic` | False |
| `clothes` | `mixed` | False |
| `shoes` | `mixed` | False |
| `trash` | `mixed` | False |
| `unknown` | `mixed` (fallback) | False |

## 5. Components & Interfaces
- **`WasteClassifier`**: Main service class providing `.classify(image)` and `.classify_with_envelope(image)`.
- **`BaseClassifierBackend`**: Abstract execution contract for inference engines.
- **`YOLOClassificationBackend`**: Ultralytics YOLOv8 runner supporting CPU/CUDA inference.
- **`MockClassificationBackend`**: Deterministic mock engine for offline testing, CI, and decoupled development.
- **`ClassMapper`**: Normalizes labels, sets hazard flags, orders bounding box coordinates, and aggregates multi-object detections.
- **`load_and_preprocess_image`**: Accepts file paths, Path objects, raw bytes, PIL Images, or NumPy arrays; validates dimensions; checks corruption; converts to RGB.

## 6. Output Contract
Returns `safaisaathi_ai.contracts.outputs.ClassificationResult`:
- `label`: `WasteClass`
- `confidence`: `Probability` (0.0 to 1.0)
- `model_name`: `str`
- `mapping_version`: `str`
- `raw_label`: `str | None`
- `hazard_flag`: `bool`
- `used_fallback`: `bool`
- `detections`: `list[Detection]` with `BoundingBox(x_min, y_min, x_max, y_max)`
