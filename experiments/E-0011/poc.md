# E-0011 — Answer-direction error at matched decision positions

**prediction not met** · audit ✓ passed · 3.69 GPU-h (measured)

- Tests **C-0039** (hypothesis, now killed): At 5.155 and 5.762 GiB the knapsack has larger total final-hidden-state error than s0le but smaller error energy in the subspace spanned by unembedding differences between the answer and its top competitors, which FP16-fidelity scores do not separate.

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

- **not met** — target_budgets_with_lower_projected_and_higher_orthogonal_energy (knapsack_vs_s0le) = 0, predicted > 1.0 · The predicted separation of error directions must occur at both target budgets.

![target_budgets_with_lower_projected_and_higher_orthogonal_energy](figures/prediction-1.svg)

## 3. Figures from the run

### Final-hidden-state error energy versus FP16, split into answer-direction and orthogonal parts

![Final-hidden-state error energy versus FP16, split into answer-direction and orthogonal parts](results/figures/energy_by_budget.png)

Mean over 201 base prompts x 4 demonstration/record orders, Qwen3-8B, knapsack vs s0le at four budgets. **How to read:** The prediction of C-0039 is that at the starred target budgets the knapsack bar is lower in the left panel and higher in the middle panel.

### Per-prompt paired differences at the two target budgets

![Per-prompt paired differences at the two target budgets](results/figures/paired_proj_vs_total.png)

Each point is one base prompt (energies averaged over 4 orders). x = total error difference, y = answer-direction error difference, knapsack minus s0le. **How to read:** Points in the lower-right quadrant are prompts where the knapsack has more total error but less answer-direction error, which is the pattern C-0039 predicts.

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

- Running and auditing: Claude 2 calls · ≈$4.66 · 8.44M tok | Codex 2 calls (CLI default 2) · 55.1k fresh of 461.0k tok
- The iteration that designed it (shared with any other experiment it designed): Claude 4 calls · ≈$1.44 · 1.00M tok | Codex 5 calls (CLI default 5) · 96.8k fresh of 587.5k tok

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._
