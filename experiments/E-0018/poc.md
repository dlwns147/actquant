# E-0018 — Does the current prefix’s competitor set matter?

**prediction not checked** · audit ✗ failed · 0 GPU-h (self_reported)

- Tests **C-0039** (hypothesis, now killed): At 5.155 and 5.762 GiB the knapsack has larger total final-hidden-state error than s0le but smaller error energy in the subspace spanned by unembedding differences between the answer and its top competitors, which FP16-fidelity scores do not separate.

## 1. What the idea changes

```mermaid
flowchart LR
  F["FP16 prose prefix"] --> C["Reference answer and five competitors"]
  F --> E["Paired head-input errors"]
  C --> O["Own competitor span"]
  C --> D["Matched donor span (changed)"]
  E --> M["Project the same errors"]
  O --> M
  D --> M
  M --> R["Compare own and donor advantages by document"]
```

## 2. Prediction vs result

- **no data** — own_minus_donor_5_155_gib (knapsack_minus_s0le) = –, predicted < 0 · A negative contrast means the current competitors give the knapsack a larger projected-error advantage at 5.155 GiB.

![own_minus_donor_5_155_gib](figures/prediction-1.svg)

- **no data** — own_minus_donor_5_762_gib (knapsack_minus_s0le) = –, predicted < 0 · A negative contrast means the current competitors give the knapsack a larger projected-error advantage at 5.762 GiB.

![own_minus_donor_5_762_gib](figures/prediction-2.svg)

## 3. Figures from the run

_None listed in `results/figures.yaml`._

## Ruled out on the way

- C-0038 (killed): At least 10% of uniformly sampled memory-feasible Qwen3-8B 16K configurations at each of 5.155 and 5.762 GiB score at or above the knapsack on fresh six-task items, so the five archived J-selected arms were too few to contain one.
- C-0041 (parked): Part of the knapsack's target-budget advantage over s0le comes from items where the 16-bit reference model is wrong and the knapsack is right, so FP16-referenced metrics score that gain as damage.
- C-0044 (parked): Compression preserves correct key addressing but causes the model to emit the superseded value of a key that was updated later in the context.
- C-0045 (parked): Compression raises the end-of-sequence logit above the required next token after a correct proper prefix of the gold answer, causing exact-match losses under greedy decoding.
- C-0046 (parked): At each of 5.155 and 5.762 GiB, at most 1% of uniformly sampled memory-feasible Qwen3-8B 16K configurations score at or above the knapsack baseline on fresh six-task items, so pool size alone cannot explain why calibration-selected configurations lose to the knapsack.
  - G-0149: The zero-GPU archive split in E-0014 could not resolve either claim: FP16-aligned binary items were too few (7 to 50 per HELMET task) to bound the FP16-wrong fraction, no margin cell had full-label FP16 scores from A100 hardware, and the descriptive counts showed no higher FP16-wrong share among knapsack exclusive wins (5 of 17 vs 9 of 17 at 5.155 GiB, 9 of 18 vs 4 of 8 at 5.762 GiB).
  - G-0153: E-0022 scored 20 such draws per budget on 600 fresh items and found none at or above the knapsack (nearest misses -13.8 and -3.7 points, both 95% intervals excluding zero, zero count reproduced in 99.75% of cluster resamples), bounding detectable winner prevalence below 13.9% per budget at 95%.
  - G-0154: killed at iter 82 by both voters: Experiment E-0022 refuted C-0038: none of 40 random full-budget allocations matched the knapsack (closest -13.8 and -3.7 points), and testing the at-most-1% version (C-0046) would cost about 165 GPU-hours with no method payoff, so this thread should stop.

## Model usage

- Running and auditing: Claude 3 calls · ≈$1.59 · 1.29M tok | Codex 2 calls (6.2-sol 1 · 6.2-astra 1) · 73.3k fresh of 436.9k tok
- The iteration that designed it (shared with any other experiment it designed): Claude 6 calls · ≈$2.75 · 2.11M tok | Codex 6 calls (CLI default 6) · 125.7k fresh of 742.2k tok

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._
