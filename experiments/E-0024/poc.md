# E-0024 — Size a locked comparison at the two target caps

**prediction not checked** · audit ✓ passed · 0.185 GPU-h (measured)


## 1. What the idea changes

_No concept diagram (the S1/S6 synthesis writes one in a `concept` block)._

## 2. Prediction vs result

_No machine-readable prediction in the prereg (`predictions` block)._

## 3. Figures from the run

### Per-task paired variability and required clusters per task, caps 5.155 and 5.762 GiB

![Per-task paired variability and required clusters per task, caps 5.155 and 5.762 GiB](results/figures/sizing.png)

Left, per-task paired SD (percentage points) of the E-0023 grid-vs-knapsack score difference, 100 pairs each, one greedy run per arm. Right, smallest equal per-task cluster count for a 2-point lead across 4 one-sided contrasts (familywise alpha 0.05, 80% joint power), under measured and doubled variance. **How to read:** Taller right-hand bars mean more independent questions per task are needed; the dashed line is the 100 per task used in E-0023.

## Model usage

- Running and auditing: Claude 2 calls · ≈$0.70 · 375.2k tok | Codex 1 calls (6.2-sol 1) · 37.6k fresh of 239.6k tok
- The iteration that designed it (shared with any other experiment it designed): Claude 2 calls · ≈$0.62 · 752.2k tok | Codex 3 calls (6.2-sol 2 · 6.2-astra 1) · 151.1k fresh of 2.44M tok

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._
