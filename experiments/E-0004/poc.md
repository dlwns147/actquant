# E-0004 — Jointly resampling repeated evaluation questions

**prediction not checked** · audit ✓ passed · 0 GPU-h (measured)


## 1. What the idea changes

_No concept diagram (the S1/S6 synthesis writes one in a `concept` block)._

## 2. Prediction vs result

_No machine-readable prediction in the prereg (`predictions` block)._

## 3. Figures from the run

### Knapsack minus s0le macro interval under five resampling units

![Knapsack minus s0le macro interval under five resampling units](results/figures/intervals_by_design.png)

Lines are pooled 95% percentile intervals (3 seeds x 10,000 replicates); tick = unchanged point estimate. row = archive-style per-task rows; row_control = rows stratified by task and question-membership group; query = all rows of an underlying question drawn together (primary); query_sepframe = query with HELMET and LongBench frames kept separate; document = LongBench document tasks clustered by source context. **How to read:** Compare each colored line's left end with the dashed zero line at 5.155 and 5.762 GiB.

## Model usage

- Running and auditing: Claude 7 calls · ≈$4.76 · 4.25M tok | Codex 4 calls (CLI default 4) · 82.8k fresh of 743.1k tok
- The iteration that designed it (shared with any other experiment it designed): Claude – | Codex –

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._
