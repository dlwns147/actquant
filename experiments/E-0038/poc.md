# E-0038 — Dependency-guided placements versus matched placements

**prediction not checked** · not run yet

- Tests **C-0134** (solution, now hypothesized): For Qwen3-8B at 16,384 tokens and a 5.762 GiB hard cap, ranking count-preserving joint compression moves by measured producer–consumer dependence yields a locked pick at least two fresh six-task percentage points better than a depth- and role-matched operator with the same actual bytes and full-document evaluation count.

## 1. What the idea changes

_No concept diagram (the S1/S6 synthesis writes one in a `concept` block)._

## 2. Prediction vs result

- **no data** [win] — macro_delta_lower_pp (dependency_vs_matched) = –, predicted < 2 · The paired lower bound exceeds the minimum gain that merits a larger evaluation.
- **no data** [kill] — macro_delta_upper_pp (dependency_vs_matched) = –, predicted < 2 · The paired upper bound excludes the planned material accuracy gain.
## 3. Figures from the run

_None listed in `results/figures.yaml`._

## Ruled out on the way

- C-0096 (killed): At 5.762 GiB on Qwen3-8B at 16,384 tokens, selecting one of 20 frozen band-uniform allocations separately for each of six tasks on 50 question clusters per task yields at least two equally weighted six-task percentage points of expected held-out advantage over selecting the best common allocation on the same question clusters.
- C-0135 (killed): For Qwen3-8B at 16,384 tokens and a 5.762 GiB hard cap, proposing compound exchanges that fund a one-bit weight upgrade with up to four cache-option changes yields a locked pick at least two fresh six-task percentage points better than ordinary weight and cache edits followed by greedy cap-fill at the same deployed bytes and evaluation count.
  - G-0155: The audited held-out six-task advantage was −3.00 percentage points, and its approximate 95% upper bound of +0.26 fell below the registered +2-point threshold.
  - G-0156: killed at iter 85 by both voters: C-0094 (what limits fixed-cost joint compression search) should next test candidate coverage because the locked per-task choices failed their practical transfer prediction and neither common choice demonstrated a lead over knapsack.
  - G-0163: engine KILL verdict of E-0039: kill condition met: macro_delta_upper_pp compound_vs_repaired = 0 (< 2.0: met)

## Model usage

- Running and auditing: Claude 2 calls · ≈$7.59 · 4.12M tok | Codex –
- The iteration that designed it (shared with any other experiment it designed): Claude 1 calls · ≈$0.28 · 470.4k tok | Codex 3 calls (6.2-sol 2 · 6-luna 1) · 186.8k fresh of 2.26M tok

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._
