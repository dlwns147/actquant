The audited grid replay established that both historical target-budget comparators exceeded their memory caps. It also locked two eligible replacements, but measured neither replacement’s benchmark score. [OBS:experiment/results/selections.csv] I propose scoring those replacements against the intact knapsack and the existing search pick on the same 600 archived questions. That comparison can identify the stronger benchmark rival on this panel while preserving the reserved questions for a prospective verdict. [OBS:../rloop/experiments/E-0013/results/panel/split.json] [INFER]

## Analysis

### C-0073 — Grid comparators exceeded their memory caps

E-0021 (the audited replay of 520 Qwen3-8B grid architectures at 16,384 tokens) reproduced all ten historical grid choices. At the two primary budgets, enforcing the repository byte cap changed the selected architecture. Each row below comes from one deterministic archive replay. Positive slack means the replacement fits. [OBS:experiment/results/selections.csv]

| Budget | Historical grid excess | Locked replacement | Replacement slack |
|---|---:|---:|---:|
| 5.155 GiB | 26,498,786 bytes | Row 344 | 1,812,766 bytes |
| 5.762 GiB | 25,903,195 bytes | Row 89 | 11,171,141 bytes |

The choice of memory formula matters to the comparison. Row 344 exceeds the cap under rotary-cache and packed-word accounting. Row 89 fits under all four tested formulas. E-0010 (the audited memory recount of the intact baselines) found that the knapsack and `s0le`, the existing prose-divergence search pick, both fit both repository caps. The repository formula therefore defines a common comparison for all three arms. [OBS:research/T12.md]

The nearest previous attempt, E-0021, measured architecture identity, memory and calibration divergence. A higher divergence for the replacement at each primary budget gives no measured ordering on the benchmark. The cheapest trivial explanation for an apparent grid gain or loss is a mismatched architecture or prompt. The experiment below checks both before interpreting scores. [OBS:experiment/results/selections.csv] [INFER]

### C-0023 — Paired variance may limit joint verdict power

The new grid scores would supply a missing paired contrast at two budgets. They cannot establish the margin required for 80% joint power on fresh items or the probability of a false loss across the other budgets. Keep the hypothesis open for testing on its registered population. [OBS:knowledge/claims.jsonl] [INFER]

### C-0056 — Retrieval may contribute little at the primary budgets

E-0010 already measured the `json_kv` contribution to the historical knapsack-minus-`s0le` eight-family difference as −0.125 and −0.0625 macro points at 5.155 and 5.762 GiB, respectively. Choosing a practical-importance threshold after seeing those values would weaken the test. The proposed six-task grid comparison uses different arms and weights and gives no reason to change this claim’s status. [OBS:knowledge/claims.jsonl] [INFER]

### C-0071 — Competitor projection may track total hidden-state error

This hypothesis predicts agreement in the signs of two hidden-state energy contrasts on held-out prose. Generated answers from the replacement grids cannot supply either contrast. There is no new evidence for this target in the grid replay. [OBS:knowledge/claims.jsonl] [OBS:experiment/results/grid_cap_manifest.json]

## Open questions

We do not know which baseline a new method must beat by the larger margin at either target. The highest-value measurement per GPU-hour is the **within-question grid-minus-knapsack score difference**, with the same question scored at both budgets. Keep each task visible. The verified HELMET study found that its application categories can have distinct trends and low correlations. [HELMET: How to Evaluate Long-Context Language Models Effectively and Thoroughly](https://arxiv.org/abs/2410.02694) [FACT:arXiv:2410.02694]

The available six-task panel has 100 rows per task. Some rows already have pilot outputs, so the whole panel must be labeled **previously assembled diagnostic panel**. Whether the corrected grid wins on untouched items remains an independent question. [OBS:../rloop/experiments/E-0013/results/panel/panel_items.jsonl] [OBS:../rloop/experiments/E-0013/results/pilot/knap7.jsonl]

## Ranked shortlist

1. **Measure both locked grids against the intact knapsack and `s0le`.** The choices are already frozen, the scorer accepts intact architectures, and one paired run supplies the missing comparison at both caps. [OBS:experiment/results/selections.csv] [OBS:tests/rloop/e0013_score2.py]
2. **Reserve prospective scoring for the locked search-method trial.** Reusing the diagnostic panel now preserves the reserved clusters and avoids selecting future methods on their verdict items. [OBS:../rloop/experiments/E-0013/results/panel/split.json] [INFER]

## Knowledge updates

The baseline correction is already supported. This proposal adds a benchmark measurement and introduces no new search hypothesis or ledger status change. [OBS:knowledge/INDEX.md] [INFER]

```refs-jsonl
{"id":"arXiv:2410.02694","title":"HELMET: How to Evaluate Long-Context Language Models Effectively and Thoroughly"}
```

```searches-jsonl
{"query":"https://arxiv.org/abs/2410.02694","where":"arXiv","purpose":"Verify the benchmark rationale for retaining per-task comparisons.","found":[{"id":"arXiv:2410.02694","title":"HELMET: How to Evaluate Long-Context Language Models Effectively and Thoroughly","relevance":"partial","note":"The study documents distinct trends across long-context task categories. It does not score the locked grid architectures."}],"conclusion":"The paper supports per-task reporting. The corrected grid comparison requires paired measurements."}
```

~~~prereg
# Preregistration — Score the two hard-cap grid replacements

**In plain words.** Measure how two memory-eligible grid configurations perform on the same questions as the existing baselines. The result identifies which comparator is stronger on this diagnostic panel, or how much uncertainty remains if the scores are close.

- Type: diagnostic
- Target claims: C-0073 (historical grid comparators exceeded the repository cap; benchmark consequence unmeasured).
- Code change: small
- Depends on: none
- Size: One frozen panel, one greedy decoding seed, six tasks × 100 question clusters, with all six budget–arm combinations paired on the same questions. A single question changes its task mean by at most one percentage point for scores in [0,1]. For independent clusters within and across tasks, paired differences in [−1,1] give a worst-case standard error of about 4.1 macro points across 600 clusters. Actual discordance is unknown. This census can measure the exact panel contrast and resolve large differences; it has no guaranteed power for a one-point population advantage.
- Inputs: Paths below are relative to `/login2-data/leesangjun/SJ/actquant/search` unless absolute. The named input directories and files were listed during design.
  - `../rloop/experiments/E-0021/results/selections.csv` and `save/awq_table/rescored/Qwen3-8B_seed_grid512_gjsdlogkeep_reg/iter_0.stats` supply the locked hashes and complete grid architectures.
  - `save/awq_table/2611101700_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_finals/archs.csv` supplies intact knapsack rows 7 and 13. `save/awq_table/2611231600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_s0le/archs.csv` supplies intact `s0le` rows 3 and 6.
  - `../rloop/experiments/E-0013/results/panel/{panel_items.jsonl,split.json}` supplies the diagnostic items, ordering and reserved-cluster exclusions. `../rloop/experiments/E-0013/results/pilot/` supplies candidate knapsack outputs and observed timings.
  - `tests/rloop/{e0013_score2.py,e0013_frame.py}`, the search repository’s evaluator and imported model, quantization and utility code, `config/qwen3.json`, `save/awq_cache/`, and `save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16/` supply the existing inference environment. The model and tokenizer are in `/data-store1/leesangjun/SSD/huggingface/Qwen/Qwen3-8B/`, mounted at `/SSD/huggingface/Qwen/Qwen3-8B/` in the job. HELMET data, task code and templates are in `/login2-data/leesangjun/SJ/HELMET/`, mounted at `/NAS/SJ/HELMET/`.
- Start from: `tests/rloop/e0013_score2.py`. Keep its online activation-aware weight quantization (`--w_method awq`), greedy generation and native task scoring. Add a small CPU preparation and analysis script. It writes six configurations, a one-configuration smoke input and a locked item manifest. Use a private run directory for temporary files.
- One-item command: After preparation writes `/tmp/t12_grid_smoke.json` inside the allocated job, run from the search root: `python3 -u tests/rloop/e0013_score2.py --w_method awq --seed 0 --cfgs /tmp/t12_grid_smoke.json --panel ../rloop/experiments/E-0013/results/panel/panel_items.jsonl --tasks json_kv --m 1 --out /tmp/t12_grid_smoke_out`
- Expected fields: One row for grid row 344 with `task`, `cluster`, `score`, `metric`, `parsed_output`, `output`, `gen_ids`, `generated_tokens`, `input_sha256`, `top20_ids`, `top20_logits` and `memory_bytes`. Expected repository memory is 5,533,326,336 bytes.
- Question: At each primary cap, which intact comparator scores higher on the six-task panel, and how does the existing search pick score against each?

## Machine-readable predictions

```predictions
- claim: C-0073
  metric: complete_paired_budget_count
  group: hard_cap_grid
  direction: above
  threshold: 1.5
  why: "Two complete budget comparisons supply both missing grid benchmark contrasts under the common repository cap."
```

## Hypotheses under test and predictions

A grid advantage gives a positive grid-minus-knapsack contrast. A knapsack advantage gives a negative contrast. The ordering may reverse between budgets. A prompt, architecture or scoring mismatch invalidates the affected comparison regardless of its magnitude. The prior memory finding gives no directional benchmark prediction.

## Design

- Manipulate only the intact configuration within each budget. Compare grid, knapsack and `s0le` using Qwen3-8B, 16,384-token context, identical A100-80GB hardware type, seed 0, templates, decoding and scorer. Freeze identities before opening outcome fields. There is no tuning.
- Use all 100 panel clusters each for `json_kv`, `kilt_nq`, `kilt_triviaqa`, `kilt_hotpotqa`, `icl_banking77` and `icl_clinic150`. Verify cluster uniqueness and exclusion from the reserved split before inference.
- Reuse a pilot row only with matching architecture, quantization, hardware type, decoding, prompt hash, cluster, scorer and genuine saved logits. If provenance is incomplete, generate the row. Never substitute a historical over-cap grid.
- Known-answer tests: Duplicating one arm must yield zero paired difference in every bootstrap draw. Adding one point on the [0,1] scale to one of 100 synthetic zero scores in one task must raise the six-task macro by exactly 1/6 percentage point. Deliberately changing one prompt hash must reject the pair.

## Metrics

Primary: Equal-weight mean of six task means, in percentage points, for grid minus knapsack at each cap. Resample question clusters within task 10,000 times with seed 0, carrying all arms and both budgets together; carry any shared underlying question jointly across tasks. Use two-sided 97.5% marginal bootstrap intervals for simultaneous coverage of the two primary contrasts by Bonferroni adjustment. Report exact finite-panel contrasts alongside the intervals.

Secondary: Report `s0le` minus each rival, native score and paired difference for every task at each tested budget, counts of uniquely correct answers, truncation counts, and generated token IDs and text. Retain first-step top-20 logits. Flag placeholder logits, nonfinite values, or disagreement between the greedy first token and the logged scores after accounting for generation processors. Resolve or regenerate flagged rows before counting the budget complete. First-token agreement alone cannot explain a later suffix error. Label the eight untested budgets and the separate historical eight-family panel as unscored in this experiment.

## Decision rule

| Outcome | Interpretation and next action | Claim status |
|---|---|---|
| Both budget comparisons pass integrity checks | Analyze each budget. An interval entirely above zero favors grid, one entirely below zero favors knapsack, and one spanning zero leaves the population ordering unresolved. Retain both baselines in future verdicts. | C-0073 remains supported by the memory replay. Record benchmark contrasts separately after audit. |
| A budget lacks complete valid pairs or fails the resource check | Report missing rows and the specific failure. Redesign only the missing comparison. | No benchmark ordering for that budget and no change to C-0073. |

## Budget

- Max GPU-hours: 8 A100-80GB hours including smoke, model loads and retries. One earlier A100 pilot took about 445–463 seconds to load each of four configurations and 150–157 seconds to score 60 items per configuration. Extrapolating to six configurations × 600 items gives about 3.4 GPU-hours before setup, checks and retries. Re-estimate from the first completed task and stop within the cap.
- Max wall-clock: 8 hours of allocated execution, excluding queue wait.

## Pseudocode

```text
Read locked hashes, extract archive[row][0], verify SHA-256 of sorted-key JSON.
Load intact baseline rows; verify budget labels and repository byte limits.
Freeze and hash the six configurations and the common question manifest.
Run the synthetic controls and one real grid item; verify memory and logits.
Inventory reusable pilot rows; score missing arm–question pairs.
Validate identical prompt hashes and scorer provenance across each paired set.
Write per-item outputs, per-task tables, paired contrasts and complete budget count.
```
~~~

~~~brief
**What changed.** The two memory-eligible grid replacements are ready for a paired benchmark test on an existing 600-question panel.

**Question.** When the grid obeys the same memory cap as the knapsack and the existing search pick, which baseline scores higher?

**Result.** C-0073 (historical grid choices exceeded their caps) has an audited answer for memory. E-0021 (the grid replay) locked row 344 at 5.155 gibibytes and row 89 at 5.762 gibibytes. We do not know yet how either scores. The proposed experiment compares all three configurations on the same questions at each budget.

**Why we think so.** The architecture choices come from the audited replay. The timing estimate comes from an earlier run on the same graphics processor type. Neither supplies benchmark evidence for the replacements.

**What would prove it wrong.** A different architecture hash, an over-cap byte count, or a mismatched prompt invalidates a benchmark comparison. A verified score difference in either direction is informative.

**Disagreements.** This was a solo proposal. The benchmark ranking has no independent review yet.

**Next.** Run one grid question, then score missing paired outputs. The estimate is about 3.4 graphics processing unit hours before overhead, capped at 8 hours. The panel is diagnostic; reserved questions remain available for a prospective verdict.
~~~

~~~research-md
# Fair grid comparisons under a hard memory cap

## Problem

C-0073 (historical grid choices exceeded their caps) affects how we judge methods that compress language-model weights and attention caches and prune cached information. A method that fits its stated budget needs a grid comparator that fits the same budget. The historical picker admitted configurations up to 0.5% above its budget.

## What is established

E-0021 (the audited grid replay) reproduced all ten historical choices from one archive of 520 Qwen3-8B configurations at 16,384 tokens. All ten exceeded their labeled repository caps. At 5.155 and 5.762 gibibytes, the excesses were 26,498,786 and 25,903,195 bytes. The replay identifies the inputs and implementation that reproduced the choices. The exact historical software revision remains uncertain.

Minimizing the stored calibration divergence among eligible configurations yielded a comparator at every charter budget. C-0086 (primary grid eligibility depends on memory accounting) records an important qualification. At 5.155 gibibytes, row 344 fits the repository cap by 1,812,766 bytes, but exceeds the cap by 308,194 bytes when counting the rotary cache and by 6,053,858 bytes under packed-word accounting. At 5.762 gibibytes, row 89 fits all four tested formulas, with a smallest margin of 973,733 bytes.

E-0010 (the audited memory recount of the intact knapsack and the existing search pick, `s0le`) established that both fit both primary repository caps. The knapsack exceeds both caps under packed-word accounting. Any deployment claim therefore needs an explicit definition of counted memory.

C-0087 (hard-cap calibration scores improved at two historical labels) records improvements at 4.548 and 6.165 gibibytes and worse scores at the other eight exact historical labels. These are calibration measurements. The replacements’ benchmark scores remain unknown.

## Current hypotheses

This thread has a supported baseline finding and an open comparison. There is no measured basis for predicting whether the corrected grid or knapsack wins at either primary budget. Related hypotheses about verdict power, retrieval’s contribution and hidden-state error require different evidence. The grid replay leaves them unresolved.

## Tried and dropped

A separate hypothesis about the historical picker duplicated a question answered directly by replay. A uniform calibration penalty was ruled out by the two budgets at which the eligible replacement improved the score.

## Open questions and next step

Score both locked grids, the intact knapsack and `s0le` on the same 100 questions from each of six tasks. Preserve generated tokens and first-step logits. Report task-level differences at each budget, including differences that cancel in the overall mean. Reuse archived outputs only when their architecture and prompt identities, scoring and execution settings match.

This previously assembled diagnostic panel can identify the stronger observed baseline and estimate uncertainty about its advantage. We do not know yet whether that ordering transfers to fresh questions. The cheapest next check uses the diagnostic panel first and preserves the reserved questions for a locked prospective trial.
~~~

```threads
threads:
  - problem: C-0073
    key_hypothesis: null
    key_solution: null
    why: "The audited replay settled grid eligibility, and paired scoring will measure the corrected benchmark baseline at both primary budgets."
```

The registered comparison supplies a missing benchmark measurement using already locked configurations. Its analysis can proceed independently of the running random-allocation experiment. [OBS:prev/decision.yaml] [INFER]

```vote
next: A
focus: [C-0073]
reason: "Analyze the paired scores of the two memory-eligible grid replacements against the intact knapsack and existing search pick to establish the benchmark baselines at both target budgets."
est_cost_gpu_h: 4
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