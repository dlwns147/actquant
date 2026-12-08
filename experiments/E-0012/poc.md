# E-0012 — Answer stability under answer-preserving shuffles

**prediction not met** · audit ✗ failed · 1.36 GPU-h (measured)

- Tests **C-0042** (hypothesis, now hypothesized): Benchmark ranking of compressed configurations follows the agreement rate of each configuration's own answers across shuffles of demonstrations or documents that leave the correct answer unchanged, without any FP16 reference.

## 1. What the idea changes

```mermaid
flowchart LR
  A[Archived paired answers] --> W["Panel weights (changed)"]
  W --> D[Paired score difference]
  M[Stored configurations] --> B[Integer-byte eligibility]
  P[Synthetic prompts] --> K[Intact model arms]
  K --> E["Error projection (changed)"]
  E --> G[Answer-direction error]
  P --> S["Prompt order (changed)"]
  S --> K
  K --> T[Agreement and correctness]
  G --> X[Discordant prompt comparison]
  T --> X
```

## 2. Prediction vs result

- **not met** — budgets_with_shuffle_agreement_matching_archived_point_order (knapsack_vs_s0le) = 1, predicted > 3.0 · The registered prediction requires higher knapsack agreement at both targets and higher s0le agreement at both controls.

![budgets_with_shuffle_agreement_matching_archived_point_order](figures/prediction-1.svg)

## 3. Figures from the run

### Shuffle agreement and accuracy, knapsack vs s0le, at four memory budgets

![Shuffle agreement and accuracy, knapsack vs s0le, at four memory budgets](results/figures/agreement_accuracy.png)

Qwen3-8B, 201 synthetic base prompts (102 in-context classification, 99 record lookup) x 4 answer-preserving orders, greedy single-token answers read through each arm's compressed cache. One run per arm (deterministic decoding). Both bar axes run from 0 to 1, so bar lengths are proportional to the plotted fractions (redrawn in fix1 after audit round 0). **How to read:** Left panel is the mean fraction of order pairs with identical answers; right panel is the mean fraction of orders answered correctly. The x labels give the archived benchmark point-estimate winner at each budget.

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

- Running and auditing: Claude 3 calls · ≈$3.52 · 2.80M tok | Codex 4 calls (CLI default 4) · 74.6k fresh of 571.5k tok
- The iteration that designed it (shared with any other experiment it designed): Claude 4 calls · ≈$1.44 · 1.00M tok | Codex 5 calls (CLI default 5) · 96.8k fresh of 587.5k tok

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._
