# Dynamic Priority Engine: Specification v1.1 (approved)

Rule-based, deterministic, no ML. Every number below lives in `configs/priority.yaml`.
Code: `src/safaisaathi_ai/priority/`. Tests: `tests/test_priority_engine.py`.

## 1. Formula

```
sub_score(f)  = piecewise-linear lookup, 0..1 (clamped at both ends)
contribution  = weight(f) × sub_score(f)
score         = 100 × Σ contribution ÷ Σ weight(available factors)
score         = max(score, any applicable safety floor)
```

One score per bin or request, from 0 to 100, and every point is traceable to a named factor.

## 2. Weights

| Factor | Bin | Request |
|---|---|---|
| Fill level | 25 | n/a |
| Predicted overflow risk | 20 | n/a |
| Fill rate | 15 | n/a |
| Waiting time | 15 | 25 |
| Quantity | 10 | 15 |
| Waste type | 8 | 15 |
| Location risk | 7 | 15 |
| SLA risk | n/a | 30 |

## 3. Sub-score rules

- **Fill level (%)**: 30→0, 60→0.40, 80→0.75, 90→0.90, 100→1.0
- **Fill rate (%/h, last 6 h, at least 2 readings)**: ≤0→0, 2→0.5, 5→1.0
- **Waiting time, bin (h since last collection)**: 0→0, 12→0.2, 24→0.5, 48→0.8, 72→1.0
- **Waiting time, request (h since `created_at`)**: 0→0, 6→0.25, 24→0.6, 48→1.0
- **Quantity, bin**: `kg = fill_pct/100 × capacity_l × 0.2 kg/L`, then 0→0, 20→0.3, 60→0.7, 120→1.0
- **Quantity, request**: severity low 0.3, medium 0.6, high 1.0
- **Waste type**: e-waste 1.0, organic 0.8, mixed 0.5, glass/plastic 0.4, metal/paper 0.3
- **Location (`zone_type`)**: hospital 1.0, market 0.9, school 0.8, commercial 0.7, residential 0.6, industrial 0.4, park 0.3
- **Overflow risk, SLA risk**: the model probability is used directly.

## 4. Missing inputs

1. A missing, unmappable or stale (fill reading older than 6 h) factor is dropped from both numerator and denominator (renormalisation).
2. If the available weight is under 50 (of 100), the item is **not scored**.
3. Anchor requirement: a bin needs fill level or overflow risk; a request needs waiting time or SLA risk. Otherwise it is not scored.
4. When any factor is missing, a final reason says so: `Based on 6 of 7 factors; missing: overflow risk`.

## 5. Safety floors (only ever raise a score)

| Rule | Minimum score |
|---|---|
| Bin fill ≥ 95% | 80 |
| Request past SLA (`hours_remaining` ≤ 0 or `breach_probability` ≥ 0.9) | 80 |
| Waste class = e-waste **and** bin fill ≥ 70% | 60 |

## 6. Levels

CRITICAL ≥ 80, HIGH 60 to <80, MEDIUM 35 to <60, LOW <35. The level is taken from the rounded score.

## 7. Hazard handling

`hazard_flag` is not added to `Bin` or any Person 3-owned contract. The engine-side input accepts an optional `hazard_flag: bool = False` (taken from `ClassificationResult.hazard_flag`). If true, the resolved waste class is e-waste. It adds no score beyond the e-waste sub-score and the e-waste floor, and it changes the reason text to `E-waste (hazardous)`.

## 8. Reasons

- One string per factor: `"Fill level 92% (+28.8 pts)"`.
- Points are on the final 0–100 scale: `100 × weight × sub_score ÷ Σ weight(available)`. The listed points sum to the score (before any floor), up to rounding.
- A factor is listed if it contributes at least 5 pts. At most 4 are listed, largest first.
- A floor that raised the score adds `Safety rule: fill ≥ 95% → minimum score 80`.
- A coverage line is appended when any factor is missing.

## 9. Output

`PriorityResult(item_id, item_type, score, rank, reasons, priority_level)`.

Ranking across a batch: score descending, then `item_id` ascending, starting at 1. Items that cannot be scored get **no rank**; they are returned in a separate `unscored` list with a reason.

`as_of` is an explicit, timezone-aware input. The engine never reads the clock.

## 10. Worked examples

### Bin
Fill 92%, 3%/h, 40 h since collection, 240 L, mixed waste, residential, overflow risk missing. Available weight = 80.

| Factor | Weight | Sub-score | Contribution | Reason pts (÷0.8) |
|---|---|---|---|---|
| Fill level | 25 | 0.920 | 23.000 | 28.75 |
| Waiting time | 15 | 0.700 | 10.500 | 13.13 |
| Fill rate | 15 | 0.667 | 10.000 | 12.50 |
| Quantity (44.16 kg) | 10 | 0.542 | 5.416 | 6.77 |
| Waste type | 8 | 0.500 | 4.000 | 5.00 |
| Location | 7 | 0.600 | 4.200 | 5.25 |
| **Total** | 80 | | **57.116** | **71.40** |

Score = 57.116 ÷ 80 × 100 = **71.4, HIGH**. No floor applies (fill < 95%).

### Request
Open 30 h, `breach_probability` 0.8, severity high, category mapped to mixed, market zone.

| Factor | Weight | Sub-score | Points |
|---|---|---|---|
| SLA risk | 30 | 0.80 | 24.0 |
| Waiting time | 25 | 0.70 | 17.5 |
| Quantity (severity) | 15 | 1.00 | 15.0 |
| Location | 15 | 0.90 | 13.5 |
| Waste type | 15 | 0.50 | 7.5 |
| **Total** | 100 | | **77.5** |

Score **77.5, HIGH**. The breach probability is under 0.9, so there is no floor.

## 11. Implementation notes (differences found in the real contracts)

These did not change the approved scoring; they only affect how inputs reach the engine.

1. **`PriorityResult.rank` is required (≥ 1)**, so an unscored item cannot be a `PriorityResult`. Unscored items are returned separately and receive no rank.
2. **`WasteRequest` has no `zone_type`.** Location risk for a request uses an optional engine-side `zone_type` input (e.g. looked up from the nearest bin). If absent, the factor is missing.
3. **Mock `bin_type` values (`community`, `public`) describe the bin, not the waste**, so they are not in the waste-class vocabulary. Waste type for a bin is missing unless the caller passes `waste_class` / `hazard_flag` or `bin_type` is a known waste word.
4. **Request categories in the mock** (`overflowing_bin`, `missed_pickup`, `illegal_dumping`) are assumed to concern general waste and map to `mixed` in the YAML vocabulary. This is an assumption pending Person 3's real vocabulary.
5. **Closed requests** (status `resolved`, `closed`, `cancelled`, `rejected`) are not scored.
6. **Contract change**: `PriorityLevel` enum (`critical`, `high`, `medium`, `low`) added to `contracts/common.py`; `priority_level: PriorityLevel | None = None` added to `PriorityResult`. No other contract changed.
