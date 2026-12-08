E-0021 (the audited replay of the Qwen3-8B grid at 16,384 tokens) reproduced all ten archived selections and found that every one exceeded its nominal memory cap under the repository formula. Applying the hard cap to the same 520 rows produced replacements at all ten charter budgets, meeting the preregistered **PROMOTE** rule. [OBS:E-0021] The two primary replacements differ in an important respect. The 5.762 GiB pick fits under every tested accounting convention, while the 5.155 GiB pick exceeds its cap under two independent recounts. Benchmark performance remains unknown. [OBS:E-0021]

## Analysis

### Decision and independent replay

C-0073 (the archived grid exceeds its memory caps) concerns the fairness of comparisons between mixed-precision search methods. The historical picker admitted memory from 100% through 100.5% of the label. The hard-cap picker admitted rows costing at most `floor(budget_GiB × 2³⁰)` bytes. Both selected the first row with the lowest stored `J`, the calibration divergence from the 16-bit reference model. [OBS:results_inbox/E-0021/prereg.md]

I reapplied both filters to the 520 ordered rows in `grid_rows.json` before reading the execution report. For all 22 decisions, my eligible counts, winning source rows, architecture hashes, scores and repository byte counts agreed with `selections.csv`. The ten historical winners also matched all ten archived identities, scores and band counts recorded in the manifest. [OBS:results_inbox/E-0021/results/grid_rows.json] [OBS:results_inbox/E-0021/results/grid_cap_manifest.json]

| Preregistered test | Threshold | Recomputed outcome |
|---|---|---|
| Historical identities reproduced | More than 9.5 of 10 | 10 of 10 |
| Gain in feasible primary targets over the archived grid, the designated win condition | More than 1.5 targets | 2 of 2 versus 0 of 2, a gain of 2 |

The engine called **PROMOTE**. The decision table records historical reproduction when all ten identities match and locks a comparator wherever a row fits under repository accounting. All integrity fixtures passed and every cap had an eligible row. The recount crossings are reportable outcomes under the written rule and do not reverse the call. Promotion establishes baseline availability under the specified formula. The experiment measured no benchmark scores, generated tokens or logits. [OBS:results_inbox/E-0021/verdict.json] [OBS:E-0021]

### Budget-by-budget results

Slack is the cap minus estimated memory, in bytes. In rows with two labels, the historical pick uses the first label and the replacement uses the second. Each row represents one decision from the same deterministic run. [OBS:results_inbox/E-0021/results/selections.csv]

| Historical / charter cap (GiB) | Archived row | Archived slack (bytes) | Eligible rows at charter cap | Replacement row | Replacement slack (bytes) | Recounts putting replacement over cap |
|---:|---:|---:|---:|---:|---:|---|
| 4.548 | 146 | −7,351,657 | 5 | 32 | +13,815,383 | None |
| 4.750 | 164 | −7,511,040 | 29 | 194 | +21,324,800 | None |
| 4.953 | 182 | −5,548,106 | 86 | 326 | +1,447,862 | Rotary cache, packed word |
| **5.155** | **314** | **−26,498,786** | **163** | **344** | **+1,812,766** | **Rotary cache, packed word** |
| 5.357 | 476 | −19,394,617 | 230 | 362 | +1,129,095 | Rotary cache, packed word |
| 5.559 / 5.560 | 332 | −27,341,841 | 286 | 202 | +41,709,117 | None |
| **5.762** | **350** | **−25,903,195** | **357** | **89** | **+11,171,141** | **None** |
| 5.964 | 123 | −6,289,746 | 442 | 221 | +1,091,022 | Packed word |
| 6.165 / 6.166 | 255 | −11,152,152 | 498 | 239 | +6,698,806 | Packed word |
| 6.368 | 519 | −9,209,889 | 519 | 387 | +58,489,951 | None |

Applying the hard cap at the two exact historical spellings also selected rows 202 and 239, from 285 and 498 eligible rows respectively. Across ten budgets, mean signed slack ± population standard deviation was −14.62 ± 8.66 million bytes for archived picks at historical labels and +15.87 ± 18.62 million bytes for replacements at charter caps. These are descriptive differences across budgets. There was one enumeration, zero random seeds and no sampling interval. [OBS:results_inbox/E-0021/results/selections.csv]

At **5.155 GiB**, row 344 exceeds the cap by **308,194 bytes** when the rotary cache is counted and by **6,053,858 bytes** under packed-word accounting. Counting only the rotary inverse-frequency vector leaves 10,177,310 bytes free. At **5.762 GiB**, row 89 fits under all three recounts, with only **973,733 bytes** free under packed-word accounting. Both archived primary picks exceed their caps under every recount. Elsewhere, inverse-frequency-only accounting makes the archived picks feasible at 4.953, 5.964 and 6.368 GiB, and packed-word accounting also does so at 6.368 GiB. [OBS:results_inbox/E-0021/results/selections.csv]

The stored calibration score rose from 0.042030 to 0.044205 at 5.155 GiB and from 0.017105 to 0.017532 at 5.762 GiB. Across the ten exact historical labels it rose at eight and fell at 4.548 and 6.165 GiB. This is possible because lower-memory rows excluded by the historical band become eligible under the hard cap. The score changes alone give no benchmark effect size. [OBS:E-0021] [INFER]

### Checks, deviations and alternative explanations

- **Known answers passed.** At a 10,000-byte cap, the historical filter selected the 10,001-byte row and the hard cap selected the 9,999-byte row. Separate fixtures verified first-row tie breaking, an exact-cap winner, an empty feasible set, decimal cap conversion and packing arithmetic. All 520 architectures were distinct, all scores finite and all repository costs integral in bytes. [OBS:results_inbox/E-0021/results/grid_cap_manifest.json]
- **A selection bug is a weak explanation for these results.** Independent enumeration reproduced every saved decision. The execution report overstates its own verification as re-deriving all 22 selections. Its check compared selected fields against the same in-memory rows. The original runner also lacked an explicit architecture-shape check and did not abort on a false aggregate integrity flag. Those omissions matter for reuse on new inputs, although the recorded checks passed on this archive. [OBS:results_inbox/E-0021/code/grid_cap_replay.py] [OBS:results_inbox/E-0021/audit_codex.md]
- **Historical provenance has a limit.** The available picker and hashed inputs reproduce all ten historical outcomes. The picker lacks version history establishing the exact November revision. Another revision producing the same ten outcomes remains possible. Random-seed variation cannot explain the observed selections because this run exhaustively enumerated a fixed archive. [OBS:E-0021] [INFER]
- **Accounting convention changes the conclusion at one primary target.** The 5.155 GiB discrepancy is large enough to change eligibility while holding the architecture fixed. E-0021 computed formula-based estimates throughout. Whether either recount describes deployed memory requires specifying which runtime allocations the cap includes. [OBS:E-0021] [INFER]
- **Execution and reporting deviations did not change the winners.** The one-budget smoke test ran in the foreground. The full CPU job finished its replay before the submission wrapper timed out during cleanup and was adopted after 1,027.21 seconds, inside the 30-minute limit. The adopted record charges 0.285337 GPU-hours despite the zero-GPU CPU submission. The auditor inspected the original job log, which is absent from the supplied snapshot. The first figure clipped two budgets and suggested a uniform score penalty. The revised figure passed re-audit without rerunning selection. The supplied experiment summary now includes the result and figure, superseding the audit’s stale-summary note. [OBS:results_inbox/E-0021/audit_codex.md] [OBS:results_inbox/E-0021/audit.json] [OBS:results_inbox/E-0021/poc.md]

## Open questions

We do not know how the locked replacements score against the intact knapsack and search picks. The cheapest first check is a CPU inventory for exact architecture-hash, item, prompt, scoring and hardware matches in existing verdict outputs. Missing matches require fresh scoring. For the 5.155 GiB result, carry the repository and alternative byte counts into the comparison so readers can tell which equal-memory claim the evidence supports. [INFER]

## Ranked shortlist

1. **Prepare paired verdict scoring for the locked primary replacements.** Freeze row 344 at 5.155 GiB and row 89 at 5.762 GiB before examining fresh verdicts. Check reusable outputs and time one missing item before estimating the GPU allocation. Report all six fresh tasks separately, with generated tokens and decision logits, and label historical-panel results separately. [INFER]
2. **Carry the byte convention into every baseline comparison.** Other threads can now use the audited grid identities under the repository formula. A trial claiming feasibility under packed-word accounting would need a separately locked eligible comparator at 5.155 GiB. [OBS:E-0021] [INFER]

There are no queued or pending experiments for this thread to cancel. [OBS:PROMPT.md]

## Knowledge updates

I propose supporting the narrowly worded repository-accounting problem at the analysis gate. C-0086 (primary grid feasibility depends on the recount) records the fixed-architecture finding. C-0087 (hard-cap selection can improve the stored grid score) records the two exceptions to a uniform score penalty. [OBS:E-0021]

```claims-jsonl
{"op":"update","id":"C-0073","status":"supported","evidence":[{"type":"log","ref":"context/codex_rounds/R13_review_by_codex.md"},{"type":"experiment","ref":"E-0021"}],"notes":"The audited deterministic replay reproduced all ten archived Qwen3-8B grid identities, scores and band counts. Every archived pick exceeded its labeled repository cap. Reapplying a hard cap to the same 520 rows supplied a different locked comparator at every charter budget. A reproduction from the hashed source architectures that places either archived primary pick within its repository cap would overturn the primary-target result.","source":"A"}
{"op":"add","id":"C-0086","kind":"observation","title":"Primary grid feasibility depends on the recount","statement":"For Qwen3-8B at 16,384 tokens, locked grid row 344 fits the 5.155 GiB repository cap by 1,812,766 bytes but exceeds it under rotary-cache and packed-word accounting, while row 89 fits the 5.762 GiB cap under every tested convention.","status":"observed","evidence":[{"type":"experiment","ref":"E-0021"}],"parents":["C-0073"],"predictions":["Repeating the packed-word recount on the locked architectures gives signed slack of −6,053,858 bytes at 5.155 GiB and +973,733 bytes at 5.762 GiB."],"falsified_by":"With the same architecture hashes and recount definitions, a nonnegative packed-word slack for row 344 or a negative slack for row 89 would overturn the reported eligibility difference.","source":"A"}
{"op":"add","id":"C-0087","kind":"observation","title":"Hard-cap grid scores improve at two labels","statement":"Across the ten exact historical Qwen3-8B budget labels, selecting the lowest stored calibration divergence under a hard cap lowered the score relative to the historical above-cap band at 4.548 and 6.165 GiB and raised it at the other eight labels.","status":"observed","evidence":[{"type":"experiment","ref":"E-0021"}],"parents":["C-0073"],"predictions":["Replaying both eligibility filters on the hashed 520-row archive yields exactly two negative hard-cap-minus-historical score differences among the ten shared labels."],"falsified_by":"A replay of the frozen archive yielding a different set of labels with a strictly negative score difference would contradict the observation.","source":"A"}
```

```threads
threads:
  - problem: C-0073
    key_hypothesis: null
    key_solution: null
    why: "The archived grid overspent every repository cap, and the audited replacements supply the baseline identities needed for a fair benchmark comparison."
```

~~~brief
**What changed.** An audited replay replaced all ten over-budget Qwen3-8B grid selections with locked choices that fit the repository’s memory formula.

**Question.** Could we reproduce the original grid choices and obtain eligible comparators from the same 520 architectures without looking at benchmark outcomes?

**Result.** E-0021 (the grid replay at 16,384 tokens) reproduced all ten archived choices. At 5.155 gibibytes, the replacement fits the repository cap by 1,812,766 bytes, but exceeds the cap by 6,053,858 bytes when cache values are counted in packed words. At 5.762 gibibytes, the replacement fits every tested convention, including packed-word accounting by 973,733 bytes.

**Why we think so.** The experiment passed audit. A separate enumeration of the saved rows reproduced every selected identity. The original job used one deterministic archive, so the differences are exact for the recorded formulas and architectures.

**What would prove it wrong.** Recomputing bytes from the same source architectures and formulas and finding either archived primary pick within its repository cap would overturn the primary overspend finding.

**Disagreements.** None recorded. Independent claim-status review is pending.

**Next.** We do not know yet how the replacements score. Check for reusable outputs and prepare a paired six-task comparison at zero graphics processing unit hours for design. Time one missing item to estimate execution cost.
~~~

~~~research-md
# Fair grid comparisons under a hard memory cap

## Problem

C-0073 (archived grid picks exceed their memory caps) affects how we judge new methods for allocating memory across model weights, the attention key and value cache, and pruning. A method that fits a fixed cap needs a grid comparator selected under the same rule. The historical grid picker instead took the best calibration score in a band extending from the budget to 0.5% above it.

## What is established

E-0010 (the audited historical memory recount) checked the knapsack baseline and the existing search pick, called `s0le`, under several byte-counting conventions. E-0021 (the audited grid replay) extended the check to the original 520 Qwen3-8B grid rows at 16,384 tokens. One deterministic run reproduced the archived architectures, scores and band counts at all ten historical labels. Each archived pick exceeded its repository cap. The archived primary picks exceeded 5.155 and 5.762 gibibytes by 26,498,786 and 25,903,195 bytes respectively.

Selecting the lowest stored calibration divergence among eligible rows produced a distinct replacement at each of the ten charter budgets. At 5.155 gibibytes, row 344 fits by 1,812,766 bytes under the repository formula. Including the rotary cache puts it 308,194 bytes over, and packed-word accounting puts it 6,053,858 bytes over. At 5.762 gibibytes, row 89 fits under all tested conventions. Its smallest margin is 973,733 bytes. These findings support the repository-accounting problem, pending independent claim-status review. The available hashed picker reproduces the historical outcomes, although the historical software revision remains uncertain.

## Current hypotheses

This thread has no live search-mechanism hypothesis. The replay establishes comparator identities and memory eligibility. Benchmark effects remain unmeasured.

Two related retrieval hypotheses remain outside the grid test. C-0055 (corruption after selecting the correct record) predicts a uniquely identifying correct prefix followed by a wrong suffix. C-0043 (different keys address the same physical record) predicts that an error follows the record when payloads are exchanged and positions counterbalanced. Reconstructing one archived prompt and checking its hash remains the cheapest prerequisite for interpreting record identity.

## Tried and dropped

A separate hypothesis about the historical picker duplicated the baseline problem. The audited replay addressed it directly with the original candidate order and scores. The stored calibration divergence improved at two historical labels and worsened at eight, so a uniform score penalty cannot be assumed.

## Open questions and next step

We do not know yet how either primary replacement scores. First check existing verdict outputs against the locked architecture hashes, prompts and hardware. Then score missing paired outputs for the six fresh tasks covering retrieval, question answering and classification. Report per-task results at each evaluated budget with generated tokens and decision logits, and report the historical panel separately. Keep the 5.155-gibibyte accounting qualification visible wherever its benchmark score is used.
~~~

The registered win condition was met, the audit passed, and repeating selection would add no information about benchmark performance. The proposal stage can prepare the missing comparison and estimate its execution cost from the actual coverage. [OBS:E-0021] [INFER]

```vote
next: P
focus: [C-0073]
reason: "The audited grid replay locked replacements at both primary budgets. Prepare paired benchmark scoring for those identities and state which memory convention makes the 5.155 GiB comparison feasible."
est_cost_gpu_h: 0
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