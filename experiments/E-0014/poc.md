# E-0014 — Exclusive-win decomposition by FP16 correctness (knapsack vs s0le)

**prediction not checked** · not run yet

- Tests **C-0041** (hypothesis, now parked): Part of the knapsack's target-budget advantage over s0le comes from items where the 16-bit reference model is wrong and the knapsack is right, so FP16-referenced metrics score that gain as damage.
- Tests **C-0047** (hypothesis, now parked): At 5.155 and 5.762 GiB, the knapsack's score advantage over s0le comes from items that FP16 answers correctly and s0le gets wrong, not from items where FP16 is wrong.
- Tests **C-0048** (hypothesis, now parked): On classification items at 5.155 and 5.762 GiB, the knapsack and s0le each correct FP16-wrong items at the same rate as they spoil FP16-correct items with the same absolute FP16 full-label margin between the gold label and the strongest competing label.

## 1. What the idea changes

```mermaid
flowchart LR
  P[same archived prompts] --> F[FP16 reference]
  P --> K[knapsack arm]
  P --> S[s0le arm]
  F --> X["FP16 correct / wrong split (changed: conditioning variable)"]
  K --> W[exclusive wins]
  S --> W
  W --> X
  X --> C["correction vs preservation contributions"]
  F --> M["FP16 full-label margin (secondary)"]
  M --> R[correction vs spoil rate per margin bin]
```

## 2. Prediction vs result

- **no data** — c41_n_families_fraction_count_contribution_lb_pos_both_budgets (knapsack_minus_s0le) = –, predicted < 0.5 · At least one eligible non-TREC-coarse family has simultaneous 95% lower bounds above zero for the FP16-wrong fraction difference, the FP16-wrong count difference and the FP16-wrong contribution difference at both 5.155 and 5.762 GiB; this is C-0041's full support rule.
- **no data** — c41_n_families_not_fraction_excluded (knapsack_minus_s0le) = –, predicted < 0.5 · At least one eligible family has a fraction-difference simultaneous upper bound above zero at both budgets; a value of zero meets the registered falsifier.
- **no data** — c46_n_families_pres_lb_pos_and_corr_ub_nonpos_both_budgets (knapsack_minus_s0le) = –, predicted < 0.5 · Preservation explains the advantage only if in one family at both budgets the FP16-correct contribution lower bound is above zero and the FP16-wrong contribution upper bound is at or below zero.
- **no data** — c47_n_cells_resolved_outside_equivalence (both_arms) = –, predicted < 0.5 · Any arm-budget-bin cell whose correction-minus-spoil interval lies entirely outside plus or minus 5 pp refutes symmetric flipping.
- **no data** — c47_all_cells_within_equivalence (both_arms) = –, predicted < 0.5 · Symmetric flipping is supported only if every eligible cell's interval lies within plus or minus 5 pp (indicator 1/0).
## 3. Figures from the run

_None listed in `results/figures.yaml`._

## Ruled out on the way

- C-0038 (killed): At least 10% of uniformly sampled memory-feasible Qwen3-8B 16K configurations at each of 5.155 and 5.762 GiB score at or above the knapsack on fresh six-task items, so the five archived J-selected arms were too few to contain one.
- C-0039 (killed): At 5.155 and 5.762 GiB the knapsack has larger total final-hidden-state error than s0le but smaller error energy in the subspace spanned by unembedding differences between the answer and its top competitors, which FP16-fidelity scores do not separate.
- C-0044 (parked): Compression preserves correct key addressing but causes the model to emit the superseded value of a key that was updated later in the context.
- C-0045 (parked): Compression raises the end-of-sequence logit above the required next token after a correct proper prefix of the gold answer, causing exact-match losses under greedy decoding.
- C-0046 (parked): At each of 5.155 and 5.762 GiB, at most 1% of uniformly sampled memory-feasible Qwen3-8B 16K configurations score at or above the knapsack baseline on fresh six-task items, so pool size alone cannot explain why calibration-selected configurations lose to the knapsack.
  - G-0151: In E-0019 on 16 held-out 4,096-token gov_report documents, the knapsack-minus-s0le projected error was resolved above zero at 5.155 GiB (+0.534, interval +0.273 to +0.772) and 5.762 GiB (+0.503, +0.225 to +0.848), meeting the preregistered kill row, with the same signs on J's 16 selection documents; the earlier synthetic-prompt test E-0011 was also adverse, so the metric ranks the knapsack wrongly on both prose and task prompts (pending the formal audit of E-0019).
  - G-0152: killed at iter 52 by both voters: E-0019 refutes C-0039 (knapsack error avoids answer-separating directions) at both target budgets on two 16-document prose sets, E-0018 had no data, and the follow-ups stay parked; close this thread once the zero-GPU-hour audit of E-0019 confirms the run.
  - G-0153: E-0022 scored 20 such draws per budget on 600 fresh items and found none at or above the knapsack (nearest misses -13.8 and -3.7 points, both 95% intervals excluding zero, zero count reproduced in 99.75% of cluster resamples), bounding detectable winner prevalence below 13.9% per budget at 95%.
  - G-0154: killed at iter 82 by both voters: Experiment E-0022 refuted C-0038: none of 40 random full-budget allocations matched the knapsack (closest -13.8 and -3.7 points), and testing the at-most-1% version (C-0046) would cost about 165 GPU-hours with no method payoff, so this thread should stop.

## Model usage

- Running and auditing: Claude 5 calls · ≈$4.70 · 2.89M tok | Codex 3 calls (6-luna 2 · CLI default 1) · 84.3k fresh of 561.3k tok
- The iteration that designed it (shared with any other experiment it designed): Claude 3 calls · ≈$1.55 · 872.8k tok | Codex 3 calls (CLI default 3) · 57.8k fresh of 351.7k tok

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._
