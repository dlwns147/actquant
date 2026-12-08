# E-0015 — Agreement decomposition of E-0012 shuffle outputs

**prediction not met** · audit ✗ failed · 0 GPU-h (measured)

- Tests **C-0049** (hypothesis, now parked): On E-0012's synthetic shuffle prompts, the difference in shuffle agreement between the knapsack baseline (multiple-choice knapsack over FP16-referenced per-layer sensitivities, used unchanged) and s0le (the project's J-search pick) at 5.155 and 5.762 GiB is explained by each arm's rate of matching the 16-bit (FP16) model's answer on the same shuffles.
- Tests **C-0050** (hypothesis, now parked): On E-0012's synthetic shuffle prompts at 5.155 and 5.762 GiB, the excess shuffle agreement of the more stable of the knapsack baseline and s0le (the J-search pick) comes from repeating the same wrong answer across shuffles, not from repeating the correct answer.
- Tests **C-0051** (hypothesis, now parked): On E-0012's synthetic prompts, the knapsack-minus-s0le shuffle agreement difference (knapsack = unchanged MCKP baseline, s0le = J-search pick) arises from document-order shuffles and depends on the gold document's position quintile, while demonstration-order shuffles show no arm difference.

## 1. What the idea changes

```mermaid
flowchart LR
  G[synthetic items from E-0012] --> S["demo / document order (changed)"]
  S --> K[knapsack arm]
  S --> L[s0le arm]
  S --> F[FP16 reference]
  K --> P[pairs of shuffled answers]
  L --> P
  P --> D["same-correct / same-wrong / different / invalid"]
  F --> M[FP16-match adjustment]
  D --> R[ranking test vs archived sign]
  D --> X[mechanism: C-0049 C-0050 C-0051]
  M --> X
```

## 2. Prediction vs result

- **no data** — sw_minus_sc_excess_5762 (more_stable_arm_minus_other_5762) = –, predicted < 0.0 · At 5.762 GiB, a positive excess of same-wrong over same-correct pair share in the more stable arm means its extra agreement comes from repeating wrong answers.
- **met** — sw_minus_sc_excess_5155 (more_stable_arm_minus_other_5155) = 0.1418, predicted > 0.0 · At 5.155 GiB, a positive excess of same-wrong over same-correct pair share in the more stable arm means its extra agreement comes from repeating wrong answers.

![sw_minus_sc_excess_5155](figures/prediction-2.svg)

- **no data** — abs_adjusted_intercept_5762 (knapsack_minus_s0le_5762) = –, predicted < 0.01 · At 5.762 GiB, an agreement gap that falls below 0.01 after adjusting for FP16-answer matching means the gap is explained by fidelity to the 16-bit model.
- **no data** — abs_adjusted_intercept_5155 (knapsack_minus_s0le_5155) = –, predicted < 0.01 · At 5.155 GiB, an agreement gap that falls below 0.01 after adjusting for FP16-answer matching means the gap is explained by fidelity to the 16-bit model.
- **not met** — abs_demo_generator_delta_5762 (knapsack_minus_s0le_5762) = 0.01307, predicted < 0.01 · At 5.762 GiB, no arm difference under demonstration-order shuffles means any agreement gap comes from document position, not answer identity.

![abs_demo_generator_delta_5762](figures/prediction-5.svg)

## 3. Figures from the run

### Where the knapsack-minus-s0le shuffle-agreement difference comes from, by budget and prompt family

![Where the knapsack-minus-s0le shuffle-agreement difference comes from, by budget and prompt family](results/figures/component_deltas.png)

E-0012 outputs (Qwen3-8B, 201 synthetic items x 4 answer-preserving orders, one greedy run per arm). Each bar is the knapsack-minus-s0le difference in the item-averaged share of order pairs that give the same correct answer (green), the same wrong answer (red) or different answers (grey). The three shares plus the invalid share sum to 1, and E-0012's parser has no invalid category, so green + red equals the agreement difference. Error bars: 95% percentile intervals from 2000 bootstrap resamples of whole items (seed 0). **How to read:** In the kv (record-lookup) panel the red same-wrong bars carry almost all of the agreement difference at 4.548, 5.155 and 5.357 GiB. In the cls (classification) panel every bar is within about 0.08 of zero. Nearly all kv same-wrong pairs are the format token ' The', not a wrong code word (see exec_report.md).

### EXPLORATORY: kv agreement difference by reconstructed gold-record position quintile

![EXPLORATORY: kv agreement difference by reconstructed gold-record position quintile](results/figures/kv_position_profile.png)

EXPLORATORY, not the registered position test. The prereg requires saved gold-record positions; E-0012 did not save them, so the positions were reconstructed from E-0012's locked prompt generator (the rebuilt prompts' SHA-256 prefixes match E-0012's for all 201 items and all 4 orders). The registered position assessment for C-0051 is therefore left unestimated. kv family only (99 items, 240 records each). Each order's gold-record position falls in one of five quintiles. A pair of orders counts with weight 1 in its quintile, or with weight 1/2 in each quintile when the two orders fall in different quintiles. The y-axis is the knapsack-minus-s0le agreement difference within each quintile. Error bars: 95% item-bootstrap intervals (2000 resamples). Panel titles give the middle-minus-edge contrast (mean of quintiles 2-4 minus the mean of quintiles 1 and 5) with its 95% item-bootstrap interval. **How to read:** Read each panel's five points and their intervals, and the middle-minus-edge contrast in the panel title. At 5.762 GiB the quintile point estimates range from -0.135 to +0.062 agreement-share units, and the middle-minus-edge contrast is -0.017 [-0.115, +0.084]. An interval that includes zero means this contrast is not resolved; it does not show that the profile is flat across the five quintiles.

## Ruled out on the way

- C-0052 (parked): Among uniformly sampled memory-feasible Qwen3-8B 16K configurations at 5.155 and 5.762 GiB (E-0013's pool, independent of the knapsack), a configuration's synthetic shuffle agreement rank-correlates positively with its fresh six-task verdict score, and more strongly than negative J (token-averaged JSD to FP16 on 16 gov_report documents, lower is better).
- C-0053 (parked): On archived HELMET ICL and RAG verdict items rerun under answer-preserving shuffles at 5.155 and 5.762 GiB, the knapsack baseline (unchanged MCKP comparator) has higher shuffle agreement than s0le (the J-search pick) on the same items within each original-correctness stratum, so its archived wins coincide with greater intrinsic stability.

## Model usage

- Running and auditing: Claude 2 calls · ≈$3.28 · 4.29M tok | Codex 2 calls (CLI default 2) · 70.8k fresh of 605.7k tok
- The iteration that designed it (shared with any other experiment it designed): Claude 5 calls · ≈$3.52 · 2.11M tok | Codex 5 calls (CLI default 5) · 97.2k fresh of 653.2k tok

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._
