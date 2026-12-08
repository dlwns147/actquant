# E-0039 — Compound exchanges versus greedy cap-fill

**KILL (engine)** · audit ✓ passed · 0 GPU-h (measured)

- Tests **C-0135** (solution, now killed): For Qwen3-8B at 16,384 tokens and a 5.762 GiB hard cap, proposing compound exchanges that fund a one-bit weight upgrade with up to four cache-option changes yields a locked pick at least two fresh six-task percentage points better than ordinary weight and cache edits followed by greedy cap-fill at the same deployed bytes and evaluation count.

## 1. What the idea changes

_No concept diagram (the S1/S6 synthesis writes one in a `concept` block)._

## 2. Prediction vs result

- **not met** [win] — macro_delta_lower_pp (compound_vs_repaired) = 0, predicted > 2.0 · The paired lower bound exceeds the gain needed to justify implementing a broader compound search.

![macro_delta_lower_pp](figures/prediction-1.svg)

- **met** [kill] — macro_delta_upper_pp (compound_vs_repaired) = 0, predicted < 2.0 · The valid comparison excludes a material gain, including exact zero for provably identical picks.

![macro_delta_upper_pp](figures/prediction-2.svg)

## 3. Figures from the run

### Exact byte balance is unreachable for every one-bit weight upgrade

![Exact byte balance is unreachable for every one-bit weight upgrade](results/figures/balance_gap.png)

Blue bars = smallest distance (bytes, log scale) between each weight-upgrade size and any sum of up to four byte-decreasing cache changes from the 5.762 GiB s0le incumbent (relaxed, slots may repeat, so this is a lower bound on the true gap). Orange = remaining bytes below target for the 8 greedy-repaired ordinary proposals (seed 119). **How to read:** Every blue bar is above zero, so no compound exchange exists and both arms keep the common incumbent; the repaired arm also never hits the target exactly.

## Ruled out on the way

- C-0096 (killed): At 5.762 GiB on Qwen3-8B at 16,384 tokens, selecting one of 20 frozen band-uniform allocations separately for each of six tasks on 50 question clusters per task yields at least two equally weighted six-task percentage points of expected held-out advantage over selecting the best common allocation on the same question clusters.
  - G-0155: The audited held-out six-task advantage was −3.00 percentage points, and its approximate 95% upper bound of +0.26 fell below the registered +2-point threshold.
  - G-0156: killed at iter 85 by both voters: C-0094 (what limits fixed-cost joint compression search) should next test candidate coverage because the locked per-task choices failed their practical transfer prediction and neither common choice demonstrated a lead over knapsack.

## Model usage

- Running and auditing: Claude 4 calls · ≈$3.40 · 2.09M tok | Codex 3 calls (6.2-sol 3) · 125.3k fresh of 846.9k tok
- The iteration that designed it (shared with any other experiment it designed): Claude 1 calls · ≈$0.28 · 470.4k tok | Codex 3 calls (6.2-sol 2 · 6-luna 1) · 186.8k fresh of 2.26M tok

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._
