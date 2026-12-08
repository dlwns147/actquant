# E-0009 — Can a module cutoff predict errors at fixed precision?

**prediction not checked** · audit ✗ failed · 0.296 GPU-h (measured)

- Tests **C-0040** (hypothesis, now hypothesized): Benchmark damage from compression is a hinge function of precision in a few specific modules, and J-selected configurations violate thresholds that the knapsack respects.

## 1. What the idea changes

```mermaid
flowchart LR
  I[Fixed bit inventory] --> P["Module receiving each width (changed)"]
  P --> M[Qwen3-8B]
  E[Shared fresh episodes] --> M
  M --> O[Answers and label logits]
  O --> D[Damage relative to FP16]
  D --> T[Sealed prediction comparison]
  H[Frozen threshold and controls] --> T
```

## 2. Prediction vs result

- **no data** — mse_gain_over_mean (heldout_5_155_GiB) = –, predicted < 0 · A positive gain means the frozen threshold predicts relative error better than constant mean precision at 5.155 GiB.

![mse_gain_over_mean](figures/prediction-1.svg)

- **no data** — mse_gain_over_raw (heldout_5_155_GiB) = –, predicted < 0 · A positive gain means the cutoff adds predictive information beyond raw widths in the same modules at 5.155 GiB.

![mse_gain_over_raw](figures/prediction-2.svg)

- **no data** — mse_gain_over_mean (heldout_5_762_GiB) = –, predicted < 0 · A positive gain means the frozen threshold predicts relative error better than constant mean precision at 5.762 GiB.

![mse_gain_over_mean](figures/prediction-3.svg)

- **no data** — mse_gain_over_raw (heldout_5_762_GiB) = –, predicted < 0 · A positive gain means the cutoff adds predictive information beyond raw widths in the same modules at 5.762 GiB.

![mse_gain_over_raw](figures/prediction-4.svg)

## 3. Figures from the run

### Simulated sensitivity of the corrected threshold analysis (CPU only, no model responses)

![Simulated sensitivity of the corrected threshold analysis (CPU only, no model responses)](results/figures/power.png)

Each point is the fraction of 100 simulated runs in which the named event occurred. The simulated analysis is the corrected version of the registered one: up to 3 modules, a predictor equal to the largest shortfall below a 3-bit cutoff with one nonnegative coefficient, leave-one-configuration-out selection with each training fold refitted, then a frozen hold-out on 16 configurations with Bonferroni-simultaneous bootstrap lower bounds (500 replicates). Simulated wrong answers share episode and query difficulty across configurations. The 0 pp points are the mean-only null. The gray curve uses knee runs only. **How to read:** The thick blue line is the per-budget success event: both simultaneous lower bounds (gain over the mean baseline and gain over raw widths) are above zero. It stays below the dashed 80 % line at every planted size up to 40 pp (maximum 62 % at 5.155 GiB, 12 % at 5.762 GiB), although the planted module is selected in 99-100 % of runs from 20 pp upward.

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

- Running and auditing: Claude 3 calls · ≈$9.46 · 5.38M tok | Codex 3 calls (CLI default 3) · 104.5k fresh of 810.4k tok
- The iteration that designed it (shared with any other experiment it designed): Claude 2 calls · ≈$0.72 · 484.7k tok | Codex 2 calls (CLI default 2) · 39.6k fresh of 260.6k tok

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._
