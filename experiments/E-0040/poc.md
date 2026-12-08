# E-0040 — Batch gain at deployment caps

**HOLD (engine)** · audit ✓ passed · 0 GPU-h (measured)

- Tests **C-0139** (solution, now hypothesized): Greedy selection by joint forecast improvement at hard deployment caps recovers late feasible calibration targets with fewer complete evaluations than equal-count singleton, byte-only, or resource-axis selection on fixed joint compression proposal streams.

## 1. What the idea changes

_No concept diagram (the S1/S6 synthesis writes one in a `concept` block)._

## 2. Prediction vs result

- **not met** [win] — both_targets_both_traces_save_one_batch (cap_gain) = 0, predicted > 0.5 · The policy reaches all four targets and leads the fastest comparator in every cell by at least 25 complete evaluations.

![both_targets_both_traces_save_one_batch](figures/prediction-1.svg)

- **not met** [kill] — no_target_cell_has_evaluation_lead (cap_gain) = 0, predicted > 0.5 · No informative target cell shows a lead over the fastest comparator.

![no_target_cell_has_evaluation_lead](figures/prediction-2.svg)

## 3. Figures from the run

### Evaluations to the archived target score at the two primary caps

![Evaluations to the archived target score at the two primary caps](results/figures/timing_primary.png)

One deterministic replay per trajectory (Llama-3.1-8B 199 rounds, Qwen3-8B 200 rounds); k = min(25, round size) slots per round for every policy; H = total replay cost. **How to read:** A dot further left reached the target with fewer complete evaluations; a grey arrow at H means the policy never shortlisted the target row. cap_gain is red.

### Pooled within-round gain recovery per policy and memory cap

![Pooled within-round gain recovery per policy and memory cap](results/figures/gain_recovery_by_cap.png)

Sum over rounds of the shortlist's improvement of the entering feasible incumbent, as % of the full batch's improvement; blank = no improvement available at that cap. **How to read:** 100 means the shortlist always contained the batch's best feasible row; compare rows within a column.

## Model usage

- Running and auditing: Claude 3 calls · ≈$6.48 · 2.85M tok | Codex 1 calls (6.2-sol 1) · 73.8k fresh of 702.5k tok
- The iteration that designed it (shared with any other experiment it designed): Claude 1 calls · ≈$0.29 · 538.0k tok | Codex 3 calls (6.2-sol 2 · 6-luna 1) · 169.6k fresh of 2.30M tok

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._
