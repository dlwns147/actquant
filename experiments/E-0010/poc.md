# E-0010 — Historical panel portability and memory eligibility

**prediction not met** · audit ✓ passed · 0 GPU-h (measured)

- Tests **C-0036** (question, now open): On archived Qwen3-8B 16K verdict outputs, does the knapsack-minus-arm difference on a six-task macro (json_kv, kilt_nq, kilt_triviaqa, kilt_hotpotqa, banking77, clinic150) have the same sign as the eight-family macro difference at each of the 10 budgets?
- Tests **C-0037** (hypothesis, now hypothesized): The knapsack's archived advantage at 5.155 and 5.762 GiB partly reflects memory miscounting, where a configuration's reported bytes differ from bytes recomputed with one formula covering weights, scales, zero points, KV codes and pruning masks.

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

- **met** — target_budgets_with_paired_95pct_panel_difference_interval_covering_zero (historical_six_minus_eight) = 2, predicted > 1.0 · The jointly resampled interval for the six-task minus eight-family contrast difference is predicted to include zero at both 5.155 and 5.762 GiB.

![target_budgets_with_paired_95pct_panel_difference_interval_covering_zero](figures/prediction-1.svg)

- **not met** — configurations_exceeding_half_percent_with_eligibility_loss_or_order_reversal (target_budget_archive) = 0, predicted > 0.0 · The accounting prediction requires at least one discrepancy above 0.5% of its budget that makes a configuration infeasible or reverses the arm memory ordering.

![configurations_exceeding_half_percent_with_eligibility_loss_or_order_reversal](figures/prediction-2.svg)

## 3. Figures from the run

### Knapsack minus s0le under the eight-family and six-task weightings, 10 budgets

![Knapsack minus s0le under the eight-family and six-task weightings, 10 budgets](results/figures/contrasts.png)

Same archived answers re-weighted; every dataset row kept and paired by row id (official HELMET rule); bars are 95% joint query-cluster bootstrap intervals (3 seeds x 10,000 replicates pooled). HELMET-200 at 4.548/5.155/5.357/5.762 GiB, HELMET-50 elsewhere. Target budgets shaded. **How to read:** At the two shaded targets both weightings give a positive point estimate; the eight-family intervals exclude zero there, the six-task intervals are wider and include zero.

### Six-task minus eight-family difference of the knapsack contrast

![Six-task minus eight-family difference of the knapsack contrast](results/figures/panel_difference.png)

Paired difference computed inside each bootstrap replicate (all-rows rule); 95% intervals. **How to read:** The interval covers zero at both targets (5.155 and 5.762 GiB); it excludes zero only at 6.165 GiB, a non-target budget.

### Bytes above or below each budget cap under four memory accountings, knapsack and s0le side by side

![Bytes above or below each budget cap under four memory accountings, knapsack and s0le side by side](results/figures/memory_slack.png)

Two aligned panels (left knapsack, right s0le; shared axes), each showing all four accountings. Cap = float(3-decimal budget) x 2^30 bytes, the cap the knapsack selection itself used (twin/qwen3_finals.py line 41). Accountings - the project formula (utils/func.py compute_memory, the selection accounting); an independent recount that keeps the project's rotary-cache table (rotary-cache convention); the same recount with only rotary inv_freq stored (inv_freq-only convention); and the inv_freq-only recount with KV codes packed 32//bits per int32 word as in the KIVI kernels. Target budgets 5.155 and 5.762 GiB are shaded. Values below -25 MiB are clipped (all accountings at 6.368 GiB for both arms, and the s0le inv_freq-only point at 5.559 GiB). Shared cap violation - at the 5.762 GiB target the KIVI word-packing accounting puts BOTH arms over the cap, the knapsack by 20,660,443 bytes and s0le by 5,296,603 bytes, so that accounting changes the baseline's eligibility as well as the knapsack's. **How to read:** Knapsack (left) - under the project formula it sits 1-51 KB below the cap at nine of ten budgets (6.368 GiB is 97 MiB below); under the rotary-cache recount it is 1.1-4.0 MiB over the cap at those nine budgets; under the inv_freq-only recount it is at least 5.9 MiB below the cap at all ten budgets; with KIVI word packing it is over the cap at eight of ten budgets, by up to 20.4 MiB. s0le (right) - under the project formula and the inv_freq-only recount it is below the cap at all ten budgets; under the rotary-cache recount it is over only at 4.548 GiB (by 4.4 MiB); with KIVI word packing it is over at four budgets (4.953, 5.762, 5.964 and 6.165 GiB, by 1.8-6.9 MiB) and 0.5 MB below at the 5.155 GiB target. At 5.762 GiB both arms are over under KIVI word packing. Every discrepancy is below 0.5% of the budget; which accounting matches deployment is unresolved.

## Ruled out on the way

- C-0022 (parked): Fresh-item scarcity limits the prospective joint verdict: at least one required HELMET or LongBench-16K task has zero eligible fresh clusters after deduplication by normalized query and source-text hash across all prior verdict, diagnostic and calibration manifests (including LongBench-E).
- C-0031 (refuted): Dependence among repeated queries makes the archived confidence interval for the knapsack advantage over the prose-search pick too narrow at 5.155 GiB.
- C-0038 (killed): At least 10% of uniformly sampled memory-feasible Qwen3-8B 16K configurations at each of 5.155 and 5.762 GiB score at or above the knapsack on fresh six-task items, so the five archived J-selected arms were too few to contain one.
- C-0039 (killed): At 5.155 and 5.762 GiB the knapsack has larger total final-hidden-state error than s0le but smaller error energy in the subspace spanned by unembedding differences between the answer and its top competitors, which FP16-fidelity scores do not separate.
- C-0041 (parked): Part of the knapsack's target-budget advantage over s0le comes from items where the 16-bit reference model is wrong and the knapsack is right, so FP16-referenced metrics score that gain as damage.
- C-0044 (parked): Compression preserves correct key addressing but causes the model to emit the superseded value of a key that was updated later in the context.
- C-0045 (parked): Compression raises the end-of-sequence logit above the required next token after a correct proper prefix of the gold answer, causing exact-match losses under greedy decoding.
- C-0046 (parked): At each of 5.155 and 5.762 GiB, at most 1% of uniformly sampled memory-feasible Qwen3-8B 16K configurations score at or above the knapsack baseline on fresh six-task items, so pool size alone cannot explain why calibration-selected configurations lose to the knapsack.
  - G-0148: Audited experiment E-0004 resampled all rows of each underlying question together (3 seeds x 10,000 replicates) and the lower 95% bound stayed positive at 5.155 GiB (+0.054 macro points, simulation bounds +0.045 to +0.066) and 5.762 GiB (+0.392), with question clustering changing variance by only about 8% at the target budgets.
  - G-0149: The zero-GPU archive split in E-0014 could not resolve either claim: FP16-aligned binary items were too few (7 to 50 per HELMET task) to bound the FP16-wrong fraction, no margin cell had full-label FP16 scores from A100 hardware, and the descriptive counts showed no higher FP16-wrong share among knapsack exclusive wins (5 of 17 vs 9 of 17 at 5.155 GiB, 9 of 18 vs 4 of 8 at 5.762 GiB).
  - G-0151: In E-0019 on 16 held-out 4,096-token gov_report documents, the knapsack-minus-s0le projected error was resolved above zero at 5.155 GiB (+0.534, interval +0.273 to +0.772) and 5.762 GiB (+0.503, +0.225 to +0.848), meeting the preregistered kill row, with the same signs on J's 16 selection documents; the earlier synthetic-prompt test E-0011 was also adverse, so the metric ranks the knapsack wrongly on both prose and task prompts (pending the formal audit of E-0019).
  - G-0152: killed at iter 52 by both voters: E-0019 refutes C-0039 (knapsack error avoids answer-separating directions) at both target budgets on two 16-document prose sets, E-0018 had no data, and the follow-ups stay parked; close this thread once the zero-GPU-hour audit of E-0019 confirms the run.
  - G-0153: E-0022 scored 20 such draws per budget on 600 fresh items and found none at or above the knapsack (nearest misses -13.8 and -3.7 points, both 95% intervals excluding zero, zero count reproduced in 99.75% of cluster resamples), bounding detectable winner prevalence below 13.9% per budget at 95%.
  - G-0154: killed at iter 82 by both voters: Experiment E-0022 refuted C-0038: none of 40 random full-budget allocations matched the knapsack (closest -13.8 and -3.7 points), and testing the at-most-1% version (C-0046) would cost about 165 GPU-hours with no method payoff, so this thread should stop.

## Model usage

- Running and auditing: Claude 3 calls · ≈$6.33 · 10.02M tok | Codex 3 calls (CLI default 3) · 100.6k fresh of 833.7k tok
- The iteration that designed it (shared with any other experiment it designed): Claude 4 calls · ≈$1.44 · 1.00M tok | Codex 5 calls (CLI default 5) · 96.8k fresh of 587.5k tok

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._
