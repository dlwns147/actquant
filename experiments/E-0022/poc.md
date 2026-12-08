# E-0022 — Band-uniform random allocations versus the knapsack on two self-built fresh panels (redesign of E-0020, itself a redesign of E-0013)

**KILL (engine)** · audit ✓ passed · 25.8 GPU-h (measured)

- Tests **C-0038** (hypothesis, now killed): At least 10% of uniformly sampled memory-feasible Qwen3-8B 16K configurations at each of 5.155 and 5.762 GiB score at or above the knapsack on fresh six-task items, so the five archived J-selected arms were too few to contain one.
- Tests **C-0043** (hypothesis, now hypothesized): Weight, cache or pruning error makes two distinct keys indistinguishable, so queries for either key retrieve the same physical record (a key occurrence at a fixed context position).
- Tests **C-0046** (hypothesis, now parked): At each of 5.155 and 5.762 GiB, at most 1% of uniformly sampled memory-feasible Qwen3-8B 16K configurations score at or above the knapsack baseline on fresh six-task items, so pool size alone cannot explain why calibration-selected configurations lose to the knapsack.
- Tests **C-0055** (hypothesis, now hypothesized): On Qwen3-8B 16K key-value retrieval, the worse compressed configuration selects the correct record and emits its record-identifying token but then corrupts the multi-token copy of the value, producing near-miss answers with a wrong suffix.
- Tests **C-0079** (observation, now observed): Across the two E-0013 pilot uniform draws on Qwen3-8B 16K json_kv (13 failures out of 20 items, knapsack 20 of 20 correct), 9 of 13 failed outputs reproduce the first 9 to 19 characters of the correct value before diverging, 7 of 13 end in degenerate digit repetition such as 555555555555, one splices the query key's last two groups into the value, and 3 of 13 are well-formed values of the wrong record, while first-token logits do not differ in decision.

## 1. What the idea changes

```mermaid
flowchart LR
  F[frame: per-layer weight, KV and pruning options] --> B["band sampler: memory in [b-0.05, b] GiB (changed)"]
  B --> D[20 draws per budget]
  K[knapsack, unchanged] --> S
  D --> S[score on 100 fresh clusters per task: P1]
  P["panels built and hashed in step 0 (changed)"] --> S
  S --> W[count draws at or above knapsack]
  W --> R["replicate nominees on disjoint panel P2 (changed)"]
  S --> T[json_kv failure types]
```

## 2. Prediction vs result

- **met** [kill] — c0038_refuted_flag (band_uniform) = 1, predicted > 0.5 · The flag is 1 when no draw ties or beats the knapsack on the main panel at either budget and that outcome recurs in at least 80% of item resamples; this has probability at most 1.5% if at least 10% of band draws are winners at each budget, so the 10% hypothesis is dead.

![c0038_refuted_flag](figures/prediction-1.svg)

- **not met** [win] — c0038_supported_flag (band_uniform) = 0, predicted > 0.5 · The flag is 1 only if at least 6 of 20 draws at each budget are confirmed winners (the exact one-sided Clopper-Pearson lower bound at level 0.9875 reaches 10%) with at least 80% reproduction; this would support the 10% hypothesis.

![c0038_supported_flag](figures/prediction-2.svg)

- **not met** [kill] — c0046_refuted_flag (band_uniform) = 0, predicted > 0.5 · The flag is 1 when at least 2 draws are confirmed winners (at or above the knapsack on both disjoint panels) at some budget and the main-panel count recurs in at least 80% of item resamples; this has probability at most about 1.7% per budget if prevalence is at most 1%, so the far-tail hypothesis is dead.

![c0046_refuted_flag](figures/prediction-3.svg)

- **met** — jsonkv_nearmiss_share (band_uniform) = 0.7029, predicted > 0.5 · At least half of failed json_kv outputs sharing the correct value's first 8 characters would repeat the pilot pattern on fresh configurations.

![jsonkv_nearmiss_share](figures/prediction-4.svg)

- **met** — jsonkv_nearmiss_share (band_uniform) = 0.7029, predicted > 0.5 · A near-miss majority among failures is what the copy-corruption hypothesis predicts; observational only.

![jsonkv_nearmiss_share](figures/prediction-5.svg)

- **not met** — jsonkv_rival_value_share (band_uniform) = 0.05805, predicted > 0.25 · A collision mechanism predicts that a sizeable share of failures is a complete value belonging to another record; below 10% would speak against it for these configurations.

![jsonkv_rival_value_share](figures/prediction-6.svg)

## 3. Figures from the run

### Band-uniform random allocations vs the knapsack at equal memory (panel P1)

![Band-uniform random allocations vs the knapsack at equal memory (panel P1)](results/figures/draw_vs_knapsack.png)

One point per random draw (20 per budget, seed 0): equal-weighted six-task mean score difference to the knapsack (rows 7 and 13) on 600 fresh items; bars = 95% cluster-bootstrap interval (2,000 resamples). **How to read:** A draw at or above the dashed line would be an apparent winner. No point reaches it at either budget; the closest are -13.8 points (5.155 GiB) and -3.7 points (5.762 GiB).

### Per-task score difference, random draw minus knapsack (panel P1)

![Per-task score difference, random draw minus knapsack (panel P1)](results/figures/per_task_diff.png)

Box = spread over the 20 draws per budget of the per-task mean difference (100 clusters per task). **How to read:** json_kv carries the largest losses, most of all at 5.155 GiB; only a few draws reach or pass zero on a single task (kilt_nq, kilt_triviaqa, banking77 at 5.762 GiB).

### How failed json_kv outputs of the random draws fail

![How failed json_kv outputs of the random draws fail](results/figures/jsonkv_typology.png)

Share of failed json_kv outputs (first value not a well-formed UUID, or score 0) that are near-misses, another record's value, or degenerate repetition; 40 draws x 100 items. **How to read:** Near-misses are the majority at both budgets (dotted line = 50%); values copied from another record stay below the 25% line (dash-dot).

## Ruled out on the way

- C-0039 (killed): At 5.155 and 5.762 GiB the knapsack has larger total final-hidden-state error than s0le but smaller error energy in the subspace spanned by unembedding differences between the answer and its top competitors, which FP16-fidelity scores do not separate.
- C-0041 (parked): Part of the knapsack's target-budget advantage over s0le comes from items where the 16-bit reference model is wrong and the knapsack is right, so FP16-referenced metrics score that gain as damage.
- C-0044 (parked): Compression preserves correct key addressing but causes the model to emit the superseded value of a key that was updated later in the context.
- C-0045 (parked): Compression raises the end-of-sequence logit above the required next token after a correct proper prefix of the gold answer, causing exact-match losses under greedy decoding.
  - G-0149: The zero-GPU archive split in E-0014 could not resolve either claim: FP16-aligned binary items were too few (7 to 50 per HELMET task) to bound the FP16-wrong fraction, no margin cell had full-label FP16 scores from A100 hardware, and the descriptive counts showed no higher FP16-wrong share among knapsack exclusive wins (5 of 17 vs 9 of 17 at 5.155 GiB, 9 of 18 vs 4 of 8 at 5.762 GiB).
  - G-0151: In E-0019 on 16 held-out 4,096-token gov_report documents, the knapsack-minus-s0le projected error was resolved above zero at 5.155 GiB (+0.534, interval +0.273 to +0.772) and 5.762 GiB (+0.503, +0.225 to +0.848), meeting the preregistered kill row, with the same signs on J's 16 selection documents; the earlier synthetic-prompt test E-0011 was also adverse, so the metric ranks the knapsack wrongly on both prose and task prompts (pending the formal audit of E-0019).
  - G-0152: killed at iter 52 by both voters: E-0019 refutes C-0039 (knapsack error avoids answer-separating directions) at both target budgets on two 16-document prose sets, E-0018 had no data, and the follow-ups stay parked; close this thread once the zero-GPU-hour audit of E-0019 confirms the run.

## Model usage

- Running and auditing: Claude 7 calls · ≈$8.77 · 4.87M tok | Codex 1 calls (6.2-sol 1) · 74.4k fresh of 802.6k tok
- The iteration that designed it (shared with any other experiment it designed): Claude 1 calls · ≈$0.64 · 1.13M tok | Codex –

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._
