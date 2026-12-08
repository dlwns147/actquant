# E-0020 — Band-uniform memory-feasible sample versus knapsack on a frozen fresh six-task panel (redesign of E-0013)

**prediction not checked** · audit ✗ failed · 0 GPU-h (self_reported)

- Tests **C-0038** (hypothesis, now killed): At least 10% of uniformly sampled memory-feasible Qwen3-8B 16K configurations at each of 5.155 and 5.762 GiB score at or above the knapsack on fresh six-task items, so the five archived J-selected arms were too few to contain one.
- Tests **C-0043** (hypothesis, now hypothesized): Weight, cache or pruning error makes two distinct keys indistinguishable, so queries for either key retrieve the same physical record (a key occurrence at a fixed context position).
- Tests **C-0046** (hypothesis, now parked): At each of 5.155 and 5.762 GiB, at most 1% of uniformly sampled memory-feasible Qwen3-8B 16K configurations score at or above the knapsack baseline on fresh six-task items, so pool size alone cannot explain why calibration-selected configurations lose to the knapsack.
- Tests **C-0055** (hypothesis, now hypothesized): On Qwen3-8B 16K key-value retrieval, the worse compressed configuration selects the correct record and emits its record-identifying token but then corrupts the multi-token copy of the value, producing near-miss answers with a wrong suffix.
- Tests **C-0079** (observation, now observed): Across the two E-0013 pilot uniform draws on Qwen3-8B 16K json_kv (13 failures out of 20 items, knapsack 20 of 20 correct), 9 of 13 failed outputs reproduce the first 9 to 19 characters of the correct value before diverging, 7 of 13 end in degenerate digit repetition such as 555555555555, one splices the query key's last two groups into the value, and 3 of 13 are well-formed values of the wrong record, while first-token logits do not differ in decision.

## 1. What the idea changes

```mermaid
flowchart LR
  F[frame: 36 layers x 9 choices] --> B["band sampler: memory in [b-0.05, b] GiB (changed)"]
  B --> D[20 draws per budget]
  K[knapsack, unchanged] --> S
  D --> S[score on 100 fresh items per task]
  S --> W[count draws >= knapsack]
  W --> G[cluster-bootstrap gate]
  S --> T["json_kv failure types (new)"]
```

## 2. Prediction vs result

- **no data** [kill] — c0038_refuted_flag (band_uniform) = –, predicted < 0.5 · The flag is 1 when no draw ties or beats the knapsack at either budget and that outcome recurs in at least 80% of item resamples; this has probability at most 1.5% if at least 10% of band draws are winners at each budget, so the 10% hypothesis is dead.
- **no data** [win] — c0038_supported_flag (band_uniform) = –, predicted < 0.5 · The flag is 1 only if the simultaneous 97.5% lower bounds on winner prevalence reach 10% at both budgets with at least 80% reproduction; with 20 draws this requires about 8 or more winners at each budget, which would support the hypothesis.
- **no data** [kill] — c0046_refuted_flag (band_uniform) = –, predicted < 0.5 · The flag is 1 when at least 2 draws tie or beat the knapsack at some budget and this recurs in at least 80% of item resamples; this has probability at most 3.4% if prevalence is at most 1% at each budget, so the far-tail hypothesis is dead.
- **no data** — jsonkv_nearmiss_share (band_uniform) = –, predicted < 0.5 · At least half of failed json_kv outputs sharing the correct value's first 8 characters would repeat the pilot pattern on fresh configurations.
- **no data** — jsonkv_nearmiss_share (band_uniform) = –, predicted < 0.5 · A near-miss majority among failures is what the copy-corruption hypothesis predicts; observational only, no payload exchange.
- **no data** — jsonkv_rival_value_share (band_uniform) = –, predicted < 0.25 · A collision mechanism predicts that a sizeable share of failures is a complete value belonging to another record; below 10% would speak against it for these configurations.
## 3. Figures from the run

_None listed in `results/figures.yaml`._

## Ruled out on the way

- C-0039 (killed): At 5.155 and 5.762 GiB the knapsack has larger total final-hidden-state error than s0le but smaller error energy in the subspace spanned by unembedding differences between the answer and its top competitors, which FP16-fidelity scores do not separate.
- C-0041 (parked): Part of the knapsack's target-budget advantage over s0le comes from items where the 16-bit reference model is wrong and the knapsack is right, so FP16-referenced metrics score that gain as damage.
- C-0044 (parked): Compression preserves correct key addressing but causes the model to emit the superseded value of a key that was updated later in the context.
- C-0045 (parked): Compression raises the end-of-sequence logit above the required next token after a correct proper prefix of the gold answer, causing exact-match losses under greedy decoding.
  - G-0149: The zero-GPU archive split in E-0014 could not resolve either claim: FP16-aligned binary items were too few (7 to 50 per HELMET task) to bound the FP16-wrong fraction, no margin cell had full-label FP16 scores from A100 hardware, and the descriptive counts showed no higher FP16-wrong share among knapsack exclusive wins (5 of 17 vs 9 of 17 at 5.155 GiB, 9 of 18 vs 4 of 8 at 5.762 GiB).
  - G-0151: In E-0019 on 16 held-out 4,096-token gov_report documents, the knapsack-minus-s0le projected error was resolved above zero at 5.155 GiB (+0.534, interval +0.273 to +0.772) and 5.762 GiB (+0.503, +0.225 to +0.848), meeting the preregistered kill row, with the same signs on J's 16 selection documents; the earlier synthetic-prompt test E-0011 was also adverse, so the metric ranks the knapsack wrongly on both prose and task prompts (pending the formal audit of E-0019).
  - G-0152: killed at iter 52 by both voters: E-0019 refutes C-0039 (knapsack error avoids answer-separating directions) at both target budgets on two 16-document prose sets, E-0018 had no data, and the follow-ups stay parked; close this thread once the zero-GPU-hour audit of E-0019 confirms the run.

## Model usage

- Running and auditing: Claude – | Codex –
- The iteration that designed it (shared with any other experiment it designed): Claude 3 calls · ≈$1.72 · 3.25M tok | Codex 2 calls (6.2-sol 1 · 6.2-astra 1) · 69.4k fresh of 458.5k tok

_Tokens and calls; ≈$ is an API-equivalent estimate, not a bill._

---
_Built by the engine from `prereg.md`, `results/metrics.json`, `results/figures.yaml`, `concept.mmd` and `audit.json`. Raw report: [exec_report.md](exec_report.md)._
