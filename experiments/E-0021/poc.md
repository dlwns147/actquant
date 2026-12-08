# E-0021 — Replay the grid and lock hard-cap comparators

**PROMOTE (engine)** · audit ✓ passed · 0.285 GPU-h (measured)

- Tests **C-0073** (problem, now supported): Under the repository's memory formula at 16K context (group size 128, residual length 128, 8-token sink), every archived Qwen3-8B grid configuration uses more memory than its nominal budget, including 5.179679 and 5.786124 GiB at the 5.155 and 5.762 GiB targets (0.024679 and 0.024124 GiB over, about 0.48% and 0.42% of the caps), so the charter's equal-memory comparison against grid is not cap-feasible as archived.

## 1. What the idea changes

_No concept diagram (the S1/S6 synthesis writes one in a `concept` block)._

## 2. Prediction vs result

- **met** — archived_identity_matches (historical_box) = 10, predicted > 9.5 · Ten architecture matches are expected if the saved picker and inputs reproduce the historical selection.

![archived_identity_matches](figures/prediction-1.svg)

- **met** [win] — feasible_target_count (hard_cap_grid vs archived_grid) = 2, predicted > 1.5 · A gain of two feasible targets means the replay supplies replacements at both primary caps where the archived selections overspend.

![feasible_target_count](figures/prediction-2.svg)

## 3. Figures from the run

### Qwen3-8B grid rows, historical box picks vs hard-cap picks

![Qwen3-8B grid rows, historical box picks vs hard-cap picks](results/figures/grid_caps.png)

(a) All 520 stored grid architectures (grey) over their full memory range (4.32-6.38 GiB, repository formula, 16,384 tokens) vs stored calibration score J; red x = replayed historical picks (identical to the archive at all 10 labels), green o = hard-cap picks, dotted lines = the 10 budget caps. (b) Signed slack (cap minus memory, MiB) of each selection per budget label; olive triangles = hard-cap picks for the alternate strings 5.560 and 6.166. (c) J(hard-cap) minus J(historical) per budget label, symlog scale. One deterministic enumeration, no seeds. **How to read:** In (b) every historical pick has negative slack (over its cap, by 5.3 to 26.1 MiB) and every hard-cap pick has positive slack. In (c) the score difference is budget-dependent: the hard-cap pick has a lower J at 4.548 and 6.165 GiB (blue bars) and a higher J at the other 8 labels (orange bars).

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

- Running and auditing: Claude 3 calls · ≈$1.63 · 1.35M tok | Codex 2 calls (6.2-sol 2) · 104.4k fresh of 746.9k tok
- The iteration that designed it (shared with any other experiment it designed): Claude 1 calls · ≈$0.27 · 506.7k tok | Codex 2 calls (6.2-astra 1 · 6.2-sol 1) · 99.4k fresh of 1.31M tok

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._
