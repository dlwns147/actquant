The audited grid replay found that the historical grid picks exceeded both primary memory caps and locked eligible replacements at 5.155 and 5.762 gibibytes (GiB). The replacements’ benchmark scores are still unknown. [OBS:experiment/results/selections.csv] The revised experiment compares those replacements with the intact knapsack on 600 paired questions. It can establish the exact panel differences, identify a clear lead if the data support one, and measure paired variability for planning a prospective trial. [OBS:../rloop/experiments/E-0013/results/panel/panel_items.jsonl] [INFER]

```response
- id: I1
  issue: "The completion metric and decision table do not change any downstream action."
  decision: alternative
  reason: "Use per-budget confidence bounds to decide which comparator sets the planning margin, or preserve both planning scenarios if the order is unresolved. Paired variation informs the power study, but the diagnostic panel cannot settle fresh-item power, and a packed-word grid rerun alone would leave the intact knapsack over cap."
  changed: "Replaced the completion prediction with per-budget confidence-bound metrics and replaced the decision rows with grid-leading, knapsack-leading, uncertain and invalid outcomes. Added paired covariance as a planning output and made a common memory convention a prerequisite for any strict-formula comparison."
- id: I2
  issue: "The 600-question panel may leave benchmark gaps of practical interest unresolved."
  decision: alternative
  reason: "The historical output directories exist, but the existing scorer has a knapsack-specific HELMET replay path and no LongBench replay path. The previous variance ratios quantify clustering effects rather than the paired variance of the new grid, so neither those ratios nor the earlier confidence intervals establish the precision of an expanded run."
  changed: "Added a CPU provenance inventory for historical reuse, an explicit precision calculation for the six-task panel, and a separate redesign criterion if additional historical scoring could change a decision."
- id: I3
  issue: "Scoring the existing search pick at both budgets adds cost without answering which charter baseline leads."
  decision: accept
  reason: "The direct contrast requires only the corrected grid and intact knapsack at each budget. The earlier search pick remains historical context."
  changed: "Removed both s0le configurations, their architecture input and their secondary contrast tables. Updated the smoke plan and runtime estimate for four budget-by-arm combinations."
```

## Analysis

### C-0073 (historical grid comparators exceeded their memory caps)

E-0021 (the audited replay of 520 Qwen3-8B grid architectures at 16,384 tokens) reproduced all ten historical grid selections in one deterministic replay. The original picker admitted architectures in a band starting at the cap and extending 0.5% above it. The replacement rule selects the lowest stored calibration divergence among eligible rows, breaking ties by archive order. [OBS:experiment/results/selections.csv] [OBS:research/T12.md]

| Budget | Historical grid excess | Locked replacement | Replacement slack under repository accounting |
|---|---:|---|---:|
| 5.155 GiB | 26,498,786 bytes | Row 344 | 1,812,766 bytes |
| 5.762 GiB | 25,903,195 bytes | Row 89 | 11,171,141 bytes |

C-0086 (grid eligibility depends on the memory recount) records that row 344 exceeds the cap under both rotary-cache and packed-word accounting, while row 89 fits under all four tested formulas. E-0010 (the audited recount of the intact knapsack and the existing search pick, `s0le`) found that both fit both repository caps. The knapsack exceeds both caps under packed-word accounting, so a stricter comparison requires establishing eligibility for both rivals before GPU scoring. [OBS:research/T12.md] [INFER]

This is a baseline correction task. The nearest prior experiment established architecture identity, eligibility, and calibration scores. The next measurement is a benchmark contrast. HELMET reports distinct trends and low correlations across its categories, supporting task-level reporting alongside the aggregate. [HELMET: How to Evaluate Long-Context Language Models Effectively and Thoroughly](https://arxiv.org/abs/2410.02694) [FACT:arXiv:2410.02694]

### C-0023 (paired variance may limit joint verdict power)

The new grid-minus-knapsack differences can supply diagnostic paired variances and cross-budget covariance for planning. Estimating the margin required for 80% joint power also needs paired differences involving the prospective pick and the fresh-item sampling design. Estimating the probability of a false loss needs the non-target budgets. E-0004 (the historical question-clustering variance check) reports variance ratios and supplies no absolute variance estimate for the corrected grid contrast. C-0023 remains hypothesized. [OBS:knowledge/claims.jsonl] [INFER]

### C-0056 (retrieval may contribute little to the historical advantage)

E-0010 already measured the weighted `json_kv` contribution to the historical knapsack-minus-`s0le` eight-family difference as −0.125 and −0.0625 macro points at 5.155 and 5.762 GiB, respectively. The proposed experiment changes both the contrast and the task weights. An importance threshold fixed after those historical values were observed would be retrospective. C-0056 receives no status update. [OBS:knowledge/claims.jsonl] [INFER]

### C-0071 (competitor projection may track total hidden-state error)

C-0071 requires paired estimates of projected and total hidden-state error on held-out prose. The grid replay and benchmark scorer supply neither measurement. C-0071 receives no status update. [OBS:knowledge/claims.jsonl] [OBS:experiment/results/grid_cap_manifest.json]

## Open questions

We do not know which baseline scores higher at either primary budget. The cheapest direct check is a within-question comparison on the frozen six-task panel. The historical HELMET-200 and LongBench-16K directories exist, but matching architecture, prompts, decoding, scoring, hardware and logits for reuse remains unverified. A CPU inventory can check this without GPU allocation. The uncertainty of the new contrast will come from its measured paired differences. [OBS:tests/rloop/e0013_score2.py] [OBS:review.md] [INFER]

## Ranked shortlist

1. **Score the two locked grids against the intact knapsack.** This supplies the missing equal-cap benchmark contrasts and empirical paired variability for both primary budgets. [OBS:experiment/results/selections.csv] [INFER]

## Knowledge updates

C-0073 remains supported by the audited memory replay and is treated here as a baseline correction task. The other targets retain their current status. There are no new research claims. [OBS:knowledge/claims.jsonl] [OBS:review.md]

```refs-jsonl
{"id":"arXiv:2410.02694","title":"HELMET: How to Evaluate Long-Context Language Models Effectively and Thoroughly"}
```

```searches-jsonl
{"query":"https://arxiv.org/abs/2410.02694","where":"arXiv","purpose":"Verify the rationale for reporting long-context benchmark results per task.","found":[{"id":"arXiv:2410.02694","title":"HELMET: How to Evaluate Long-Context Language Models Effectively and Thoroughly","relevance":"partial","note":"The study reports distinct trends and low correlations across application categories."}],"conclusion":"The paper supports retaining task-level comparisons alongside the macro score."}
```

~~~prereg
# Preregistration — Paired scoring of hard-cap grid and knapsack

**In plain words.** Score the corrected grid and intact knapsack on the same questions at each primary memory cap. A clear lead sets the planning margin for the prospective trial at that budget. A close result leaves both planning scenarios active and supplies paired variability for sizing that trial.

- Type: diagnostic
- Target claims: C-0073 (historical grid comparators exceeded the repository cap and their replacements’ benchmark performance is unknown).
- Code change: small
- Depends on: none
- Size: One deterministic decoding run per configuration. Use 100 distinct question clusters per task across six tasks, paired across both arms and both budgets. For paired scores in [−1,1] and independent clusters, the worst-case macro standard error is approximately 4.1 percentage points. Under a normal approximation, a 97.5% marginal interval can exclude zero for an observed 3-point gap only if its standard error is below about 1.34 points. This corresponds to a root-mean-square within-task paired standard deviation below about 0.33 on the unit score scale at this sample size. Actual paired variability is unknown and will be reported. The panel measures exact finite-panel differences and has no guaranteed precision for a one-point population difference.
- Inputs: Paths are relative to `/login2-data/leesangjun/SJ/actquant/search` unless absolute. The primary paths were checked from that root.
  - `../rloop/experiments/E-0021/results/selections.csv` and `save/awq_table/rescored/Qwen3-8B_seed_grid512_gjsdlogkeep_reg/iter_0.stats` provide the locked grid identities and complete architectures.
  - `save/awq_table/2611101700_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_finals/archs.csv` supplies intact knapsack rows 7 and 13. Its sibling directories `m_helmet200_a100` and `m_lb16k_a100` supply the optional CPU inventory of historical output availability.
  - `../rloop/experiments/E-0013/results/panel/{panel_items.jsonl,split.json}` supplies the 600 diagnostic questions, cluster order and reserved split. `../rloop/experiments/E-0013/results/pilot/{knap7.jsonl,knap13.jsonl,timing_x.json}` supplies candidate reusable outputs and pilot timings.
  - `tests/rloop/{e0013_score2.py,e0013_frame.py}`, the imported evaluator, model and utility code in the search repository, `config/qwen3.json`, `save/awq_cache/` and `save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16/` supply the inference environment. Model and tokenizer files are under `/data-store1/leesangjun/SSD/huggingface/Qwen/Qwen3-8B/`, mounted at `/SSD/huggingface/Qwen/Qwen3-8B/`. HELMET data and templates are under `/login2-data/leesangjun/SJ/HELMET/`, mounted at `/NAS/SJ/HELMET/`.
- Start from: `tests/rloop/e0013_score2.py` in panel mode. Use online activation-aware weight quantization (`--w_method awq`), native scoring and greedy decoding. Add CPU preparation and analysis for locked configuration inputs, provenance checks, paired intervals and timing. Use a private job directory for generated files.
- One-item command: After preparation writes a JSON list with the single named grid row 344 and its architecture to `/tmp/t12_grid_smoke.json` inside the allocated job, run from the search root: `python3 -u tests/rloop/e0013_score2.py --w_method awq --seed 0 --cfgs /tmp/t12_grid_smoke.json --panel ../rloop/experiments/E-0013/results/panel/panel_items.jsonl --tasks json_kv --m 1 --out /tmp/t12_grid_smoke_out`
- Expected fields: One output row with configuration, task, cluster, score, parsed output, text, generated token IDs and count, prompt hash, first-step top-20 token IDs and logits, and repository memory of 5,533,326,336 bytes.
- Question: At each primary cap, which comparator leads on the six-task diagnostic panel and how precisely is the lead estimated?

## Machine-readable predictions

Emit these directional readouts only for complete, valid budget comparisons. A bound below or above zero determines the planning action independently for each budget.

```predictions
- claim: C-0073
  metric: grid_minus_knapsack_lower_97_5_pp
  group: budget_5_155
  direction: above
  threshold: 0
  why: "A positive lower bound makes the corrected grid the leading planning comparator at 5.155 GiB."
- claim: C-0073
  metric: grid_minus_knapsack_upper_97_5_pp
  group: budget_5_155
  direction: below
  threshold: 0
  why: "A negative upper bound makes the knapsack the leading planning comparator at 5.155 GiB."
- claim: C-0073
  metric: grid_minus_knapsack_lower_97_5_pp
  group: budget_5_762
  direction: above
  threshold: 0
  why: "A positive lower bound makes the corrected grid the leading planning comparator at 5.762 GiB."
- claim: C-0073
  metric: grid_minus_knapsack_upper_97_5_pp
  group: budget_5_762
  direction: below
  threshold: 0
  why: "A negative upper bound makes the knapsack the leading planning comparator at 5.762 GiB."
```

## Hypotheses under test and predictions

| Explanation | Diagnostic outcome |
|---|---|
| The corrected grid leads on this diagnostic population. | The simultaneous interval lies above zero at the affected budget. |
| The intact knapsack leads on this diagnostic population. | The simultaneous interval lies below zero at the affected budget. |
| The comparison has insufficient precision to rank the rivals. | The interval includes zero. |
| An apparent difference comes from mismatched inference or scoring. | The architecture, prompt, decoding, scoring, or output provenance check fails. |

## Design

- Change only the intact architecture within each budget. Hold Qwen3-8B, 16,384-token context, A100-80GB hardware type, seed 0, templates, decoding and scoring fixed. Use the locked grid choices and unchanged knapsack as the measured rival. Freeze configuration hashes before reading scores.
- Use the 100 registered clusters per task for `json_kv`, `kilt_nq`, `kilt_triviaqa`, `kilt_hotpotqa`, `icl_banking77` and `icl_clinic150`. Verify uniqueness and exclusion of reserved clusters before inference.
- Reuse pilot rows only when architecture, quantization, hardware, decoding, prompt, cluster, scorer and genuine logits match. Run missing arms in parallel after the smoke check. Inventory historical output coverage and provenance on the CPU. Keep historical scoring outside this allocation.
- Known-answer checks: Identical arms yield zero in every bootstrap draw. Raising one of 100 synthetic zero scores to one in one task raises the six-task macro by exactly one-sixth of a percentage point. A changed prompt hash rejects its pair.

## Metrics

The primary metric is grid minus knapsack in percentage points, calculated as an equal-weight mean of six task differences at each cap. Report exact panel values and two-sided 97.5% marginal intervals for simultaneous coverage across the two budgets. Use 10,000 paired question-cluster bootstrap draws with seed 0, carrying both arms and budgets together and preserving any shared underlying query across tasks.

Report every task at both budgets with native and paired scores, output types, generated text and token IDs, truncation counts, and first-step logits. Investigate placeholder or nonfinite logits and unexplained disagreement between the generated first token and greedy scores. A failed provenance or logit check excludes the row until resolved. Report taskwise paired variance and cross-budget covariance as diagnostic planning inputs. Label the eight other budgets and the historical eight-family verdict as unscored here.

## Decision rule

| Outcome | Interpretation and action | Claim status and next stage |
|---|---|---|
| Lower bound exceeds zero at a budget. | Use grid as the leading comparator in prospective power scenarios for that budget. Apply the same paired variability reporting to either direction of lead. | Analyze in A. C-0073 remains supported. |
| Upper bound is below zero at a budget. | Use knapsack as the leading comparator in prospective power scenarios for that budget. | Analyze in A. C-0073 remains supported. |
| Valid interval includes zero. | Carry both rival orderings into planning. Request a separate historical redesign only if the inventory establishes feasible pairs and a precision calculation shows that collecting them could change an identified decision. | Analyze in A. C-0073 remains supported and ordering stays unresolved. |
| A budget fails the integrity or resource gate. | Report the failure and redesign the affected comparison if it can be recovered. | Use D for the affected comparison. |

The prospective charter verdict retains both baselines. Any stricter memory comparison first requires an agreed accounting convention and eligible intact comparators under that convention.

## Budget

- Max GPU-hours: 8 on A100-80GB, including the smoke check, loads and retries. Four configurations at roughly 445–463 seconds to load and 150–157 seconds per 60 questions imply about 2.2 GPU-hours for four full 600-question runs before setup and retries. Re-estimate after the first completed task.
- Max wall-clock: 8 hours of allocated execution excluding queue wait.

## Pseudocode

```text
Verify locked architecture hashes and recompute the common caps.
Freeze four configurations and the common question manifest.
Check synthetic controls and run one real grid question.
Validate reusable pilot rows and score missing pairs in parallel.
Check completeness, output provenance and paired prompt hashes.
Write task tables, tokens, logits, paired intervals and covariance.
Inventory historical artifacts separately and record whether a paired replay is feasible.
```
~~~

~~~brief
**What changed.** The experiment now compares the two corrected grid configurations directly with the knapsack and specifies what to do if either baseline leads or the scores are too close to rank.

**Question.** Under the same memory cap, which baseline sets the harder benchmark target?

**Result.** E-0021 (the audited grid replay) locked row 344 at 5.155 gibibytes and row 89 at 5.762 gibibytes. We do not know yet how they score. The cheapest direct check pairs each grid configuration with the intact knapsack on the same 600 diagnostic questions and preserves the reserved questions for the prospective trial.

**Why we think so.** The memory correction was tested by an audited experiment. The benchmark ranking is unknown. Earlier timing on the same graphics processor type supports the cost estimate.

**What would prove it wrong.** A mismatched prompt, architecture hash or score would invalidate the affected comparison. A confidence interval that includes zero would leave the leading comparator unresolved.

**Disagreements.** The reviewer favored a larger historical replay and a stricter memory follow-up. The historical replay needs verified inputs and compatible scoring. The stricter accounting also puts the intact knapsack over budget.

**Next.** Score one real question to verify the pipeline, then score the missing pairs in parallel. The estimate is about 2.2 graphics processing unit hours before setup and retries, with an 8-hour cap.
~~~

~~~research-md
# Fair grid comparisons under a hard memory cap

## Problem

C-0073 (archived grid comparators exceeded their memory caps) affects comparisons of methods that compress language-model weights, compress the attention key and value cache, and prune cached information. The historical picker admitted configurations up to 0.5% above their stated memory budgets.

## What is established

E-0021 (the audited grid replay) reproduced ten historical choices from one archive of 520 Qwen3-8B configurations at 16,384 tokens. All ten exceeded their labeled repository caps. At 5.155 and 5.762 gibibytes, the historical picks exceeded their caps by 26,498,786 and 25,903,195 bytes, respectively. The replay identified inputs and code that reproduce the choices. The exact historical software revision remains uncertain.

C-0086 (grid eligibility depends on the memory accounting convention) captures a qualification from the same replay. At 5.155 gibibytes, grid row 344 fits the repository cap by 1,812,766 bytes. Counting the rotary cache puts it 308,194 bytes over, and packed-word accounting puts it 6,053,858 bytes over. At 5.762 gibibytes, row 89 fits all four tested formulas, with a smallest margin of 973,733 bytes.

E-0010 (the audited recount of the intact knapsack and existing search pick) established that both fit both primary repository caps. The knapsack exceeds both caps under packed-word accounting. Any comparison under a different convention needs a common eligibility check before scoring.

C-0087 (enforcing the cap improved calibration scores at two historical labels) records a secondary result from the audited replay. Calibration divergence improved at 4.548 and 6.165 gibibytes and worsened at the other eight exact historical labels. We do not know yet how the replacements perform on benchmark questions.

## Current hypotheses

The supported finding concerns baseline eligibility. There is no measured direction for the corrected grid’s benchmark difference. C-0023 (paired variability may limit the power of the prospective verdict) remains hypothesized. The new baseline comparison can estimate variability for planning. Testing that hypothesis requires paired scores involving a locked prospective pick and coverage of the non-target budgets.

## Tried and dropped

A separate explanation for the historical picker duplicated the question answered by replay. The replay also ruled out a uniform calibration penalty because enforcing the cap improved the calibration score at two budgets.

## Open questions and next step

Compare the locked grid and intact knapsack on 100 questions from each of six tasks. Report task scores, generated tokens and first-step logits at both primary budgets. Use a clear lead to set the planning margin for the prospective trial. If the uncertainty includes a tie, carry both comparator orderings into planning and use the measured paired differences to estimate precision.

The older benchmark directories exist. We do not know yet which of their outputs can be matched to the same prompts, configurations and scoring settings. A CPU inventory is the cheapest first check. The diagnostic comparison preserves the reserved questions for the prospective verdict.
~~~

The paired diagnostic is ready to queue, and its analysis can proceed independently of the running random-allocation experiment. [OBS:prev/decision.yaml] [INFER]

```vote
next: A
focus: [C-0073]
reason: "Analyze paired scores for C-0073, the correction of over-cap grid comparators, to determine which eligible baseline leads at each primary cap and measure uncertainty for prospective planning."
est_cost_gpu_h: 3
unresolved_fatal: []
kill: []
park: []
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: high
escalate: false
escalate_reason: ""
```