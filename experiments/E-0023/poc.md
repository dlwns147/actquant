# E-0023 — Paired scoring of hard-cap grid and knapsack

**prediction not met** · audit ✓ passed · 0 GPU-h (measured)

- Tests **C-0073** (problem, now supported): Under the repository's memory formula at 16K context (group size 128, residual length 128, 8-token sink), every archived Qwen3-8B grid configuration uses more memory than its nominal budget, including 5.179679 and 5.786124 GiB at the 5.155 and 5.762 GiB targets (0.024679 and 0.024124 GiB over, about 0.48% and 0.42% of the caps), so the charter's equal-memory comparison against grid is not cap-feasible as archived.

## 1. What the idea changes

_No concept diagram (the S1/S6 synthesis writes one in a `concept` block)._

## 2. Prediction vs result

- **not met** — grid_minus_knapsack_lower_97_5_pp (budget_5_155) = -2.667, predicted > 0.0 · A positive lower bound makes the corrected grid the leading planning comparator at 5.155 GiB.

![grid_minus_knapsack_lower_97_5_pp](figures/prediction-1.svg)

- **not met** — grid_minus_knapsack_upper_97_5_pp (budget_5_155) = 2, predicted < 0.0 · A negative upper bound makes the knapsack the leading planning comparator at 5.155 GiB.

![grid_minus_knapsack_upper_97_5_pp](figures/prediction-2.svg)

- **not met** — grid_minus_knapsack_lower_97_5_pp (budget_5_762) = -1.167, predicted > 0.0 · A positive lower bound makes the corrected grid the leading planning comparator at 5.762 GiB.

![grid_minus_knapsack_lower_97_5_pp](figures/prediction-3.svg)

- **not met** — grid_minus_knapsack_upper_97_5_pp (budget_5_762) = 2.333, predicted < 0.0 · A negative upper bound makes the knapsack the leading planning comparator at 5.762 GiB.

![grid_minus_knapsack_upper_97_5_pp](figures/prediction-4.svg)

## 3. Figures from the run

### Grid minus knapsack per task at each memory cap

![Grid minus knapsack per task at each memory cap](results/figures/paired_diff.png)

Points are exact panel differences over 100 question clusters per task (seed 0, greedy, one run per configuration); bars are two-sided 97.5% paired cluster-bootstrap intervals (10,000 draws); red = equal-weight six-task macro. **How to read:** A macro bar entirely right of the dashed zero line means the grid leads at that cap; entirely left means the knapsack leads; crossing zero means unresolved.

### Native task scores of the four configurations

![Native task scores of the four configurations](results/figures/task_scores.png)

Mean native HELMET metric (%) over 100 clusters per task for each arm at each cap. **How to read:** Compare adjacent bars within a task; differences are the per-task values in paired_diff.png.

## Ruled out on the way

- C-0038 (killed): At least 10% of uniformly sampled memory-feasible Qwen3-8B 16K configurations at each of 5.155 and 5.762 GiB score at or above the knapsack on fresh six-task items, so the five archived J-selected arms were too few to contain one.
- C-0039 (killed): At 5.155 and 5.762 GiB the knapsack has larger total final-hidden-state error than s0le but smaller error energy in the subspace spanned by unembedding differences between the answer and its top competitors, which FP16-fidelity scores do not separate.
- C-0041 (parked): Part of the knapsack's target-budget advantage over s0le comes from items where the 16-bit reference model is wrong and the knapsack is right, so FP16-referenced metrics score that gain as damage.
- C-0044 (parked): Compression preserves correct key addressing but causes the model to emit the superseded value of a key that was updated later in the context.
- C-0045 (parked): Compression raises the end-of-sequence logit above the required next token after a correct proper prefix of the gold answer, causing exact-match losses under greedy decoding.
- C-0046 (parked): At each of 5.155 and 5.762 GiB, at most 1% of uniformly sampled memory-feasible Qwen3-8B 16K configurations score at or above the knapsack baseline on fresh six-task items, so pool size alone cannot explain why calibration-selected configurations lose to the knapsack.
  - G-0149: The zero-GPU archive split in E-0014 could not resolve either claim: FP16-aligned binary items were too few (7 to 50 per HELMET task) to bound the FP16-wrong fraction, no margin cell had full-label FP16 scores from A100 hardware, and the descriptive counts showed no higher FP16-wrong share among knapsack exclusive wins (5 of 17 vs 9 of 17 at 5.155 GiB, 9 of 18 vs 4 of 8 at 5.762 GiB).
  - G-0151: In E-0019 on 16 held-out 4,096-token gov_report documents, the knapsack-minus-s0le projected error was resolved above zero at 5.155 GiB (+0.534, interval +0.273 to +0.772) and 5.762 GiB (+0.503, +0.225 to +0.848), meeting the preregistered kill row, with the same signs on J's 16 selection documents; the earlier synthetic-prompt test E-0011 was also adverse, so the metric ranks the knapsack wrongly on both prose and task prompts (pending the formal audit of E-0019).
  - G-0152: killed at iter 52 by both voters: E-0019 refutes C-0039 (knapsack error avoids answer-separating directions) at both target budgets on two 16-document prose sets, E-0018 had no data, and the follow-ups stay parked; close this thread once the zero-GPU-hour audit of E-0019 confirms the run.
  - G-0153: E-0022 scored 20 such draws per budget on 600 fresh items and found none at or above the knapsack (nearest misses -13.8 and -3.7 points, both 95% intervals excluding zero, zero count reproduced in 99.75% of cluster resamples), bounding detectable winner prevalence below 13.9% per budget at 95%.
  - G-0154: killed at iter 82 by both voters: Experiment E-0022 refuted C-0038: none of 40 random full-budget allocations matched the knapsack (closest -13.8 and -3.7 points), and testing the at-most-1% version (C-0046) would cost about 165 GPU-hours with no method payoff, so this thread should stop.

## Model usage

- Running and auditing: Claude 3 calls · ≈$6.54 · 2.45M tok | Codex 1 calls (6.2-sol 1) · 63.9k fresh of 668.2k tok
- The iteration that designed it (shared with any other experiment it designed): Claude 1 calls · ≈$0.35 · 478.4k tok | Codex 2 calls (6.2-astra 1 · 6.2-sol 1) · 109.3k fresh of 1.08M tok

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._
