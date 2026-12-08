# E-0041 — One-edit repair from the next larger cap

**HOLD (engine)** · audit ✓ passed · 0 GPU-h (measured)

- Tests **C-0140** (solution, now hypothesized): A one-setting feasible repair of the previously measured incumbent at the next larger memory cap produces more tight-cap calibration improvements than an exact-byte-matched one-setting mutation of the tight-cap incumbent.

## 1. What the idea changes

_No concept diagram (the S1/S6 synthesis writes one in a `concept` block)._

## 2. Prediction vs result

- **not met** [win] — robust_extra_record_on_both_traces (cross_cap_repair) = 0, predicted > 0.5 · Each informative trace has at least one more record-improving repair after every whole-round deletion and in the full sample.

![robust_extra_record_on_both_traces](figures/prediction-1.svg)

- **not met** [kill] — neither_trace_has_positive_record_advantage (cross_cap_repair) = 0, predicted > 0.5 · Neither informative trace shows a positive net record gain under any whole-round deletion or in the full sample.

![neither_trace_has_positive_record_advantage](figures/prediction-2.svg)

## 3. Figures from the run

### How far each round's proposals are from the two incumbents the test would use as parents

![How far each round's proposals are from the two incumbents the test would use as parents](results/figures/edit_distance_to_parents.png)

Per round, the minimum number of changed coordinates (out of 352 for Llama, 396 for Qwen3) between any proposal of that round and the best earlier allocation within the tight cap (solid) or within the next larger cap (dashed), for the 5.155 and 5.762 GiB caps; dotted grey = median proposal's distance to its nearest earlier allocation (any cap). One seed-0 trajectory per model. **How to read:** The experiment needs proposals at distance exactly 1 (black line) from both incumbents in the same round. Solid and dashed lines stay well above 1 in every round except a few Qwen3 rounds whose distance-1 child exceeded the tight cap, so no matched pair exists.

## Model usage

- Running and auditing: Claude 3 calls · ≈$6.60 · 3.02M tok | Codex 1 calls (6.2-sol 1) · 60.8k fresh of 518.3k tok
- The iteration that designed it (shared with any other experiment it designed): Claude 1 calls · ≈$0.29 · 538.0k tok | Codex 3 calls (6.2-sol 2 · 6-luna 1) · 169.6k fresh of 2.30M tok

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._
