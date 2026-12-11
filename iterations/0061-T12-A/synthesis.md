E-0021 (the audited replay of the Qwen3-8B grid at 16,384 tokens) reproduced all ten archived choices and confirmed that every one exceeded its labeled cap under the repository’s memory formula. Reapplying a hard cap to the same 520 architectures produced eligible replacements at both primary budgets, meeting the preregistered **PROMOTE** rule and supporting C-0073 (the archived grid exceeds its memory caps). [OBS:E-0021] The earlier audited baseline recount also settles part of the review question. The replacement grid, intact knapsack and existing search pick all fit at both budgets under repository accounting. Under packed-word accounting, even the intact knapsack exceeds both caps. Benchmark performance remains unknown. [OBS:E-0010] [OBS:E-0021]

```response
- id: I1
  issue: "The 5.155 GiB replacement crosses its cap under two recounts, so a fair benchmark comparison needs one byte-counting rule for every arm."
  decision: alternative
  reason: "The audited baseline recount confirms that all three arms fit at both targets under the repository formula already specified for selection, so use that formula for the primary comparison and publish the other counts alongside it. If a different formula governs a future comparison, enumerate all 520 grid rows at both targets and check the intact baselines under that formula before scoring. [OBS:E-0010] [OBS:E-0021]"
- id: I2
  issue: "The adopted job record charges one GPU and 0.285337 GPU-hours for a CPU-only replay."
  decision: accept
  reason: "Job 1714686 requested zero GPUs, so its charge should be corrected to zero and the dependent budget totals regenerated once. The correction is recorded here and remains pending in the ledger. [OBS:results_inbox/E-0021/results/jobs.jsonl] [OBS:results_inbox/E-0021/audit_codex.md]"
- id: I3
  issue: "The execution report describes an internal consistency check as a re-derivation of all 22 selections."
  decision: accept
  reason: "The runner checked selected fields against the same in-memory rows. A separate enumeration from the exported candidate table reproduced all 22 winners, and the ten historical winners also matched the archived identities, scores and band counts. [OBS:results_inbox/E-0021/code/grid_cap_replay.py] [OBS:results_inbox/E-0021/results/grid_rows.json] [OBS:E-0021]"
```

## Analysis

### Convergent findings

The historical picker admitted architectures costing between 100% and 100.5% of the labeled budget. The hard-cap picker admitted architectures costing at most `floor(budget_GiB × 2³⁰)` bytes, where GiB means gibibytes. Both picked the first eligible row with the lowest stored `J`, the calibration divergence from the 16-bit reference model. Candidate order, scores and model settings were fixed. [OBS:results_inbox/E-0021/prereg.md]

| Preregistered test | Decision threshold | Result from one deterministic enumeration |
|---|---|---|
| Reproduce archived architecture identities | More than 9.5 of 10 | All 10 matched. All 10 stored scores and candidate counts within the historical band also matched. |
| Increase the number of feasible primary targets over the archived grid | Gain greater than 1.5 targets | The hard cap covered 2 of 2 under repository accounting. The archived grid covered 0 of 2. |

The engine called **PROMOTE** on the second row. The written decision table locks a comparator wherever an eligible row exists under repository accounting and requires reporting any recount that changes eligibility. Its mismatch, empty-set and failed-integrity branches did not trigger. Both archived primary picks exceeded their caps under all four formulas, so the claim’s preregistered falsifier did not occur. [OBS:results_inbox/E-0021/verdict.json] [OBS:E-0021]

I reapplied both filters to the 520 ordered entries in the exported candidate table. For all 22 decisions, the eligible count, first minimum, architecture hash, stored score and repository byte count matched the saved selections. This checks selection from the exported costs. It does not independently measure the model’s memory during inference. [OBS:results_inbox/E-0021/results/grid_rows.json] [OBS:results_inbox/E-0021/results/selections.csv]

### Budget-by-budget results

Signed slack is the cap minus estimated memory. Positive values fit. Where the historical and charter labels differ, each slack uses its own exact label. The candidate counts and replacement rows below use the charter caps. [OBS:results_inbox/E-0021/results/selections.csv]

| Historical / charter cap (GiB) | Archived row | Archived slack (bytes) | Eligible rows of 520 | Replacement row | Replacement slack (bytes) | Recounts putting replacement over cap |
|---|---:|---:|---:|---:|---:|---|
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

At the two exact historical labels, hard-cap selection also returned rows 202 and 239, from 285 eligible rows at 5.559 GiB and 498 at 6.165 GiB. Mean signed slack ± population standard deviation across the ten budgets was −14.62 ± 8.66 million bytes for archived choices and +15.87 ± 18.62 million bytes for charter-cap replacements. These spreads describe differences between budgets. The run used zero random seeds, so there is no seed-level spread or sampling interval. [OBS:results_inbox/E-0021/results/selections.csv]

### The same cap applied to every arm

E-0010 (the audited memory recount of the intact knapsack and `s0le`, the project’s existing calibration-search pick) contains the baseline values requested in review. Joining its primary-budget records to E-0021 gives the following signed slack in **bytes**. The rotary-cache and inverse-frequency-only columns differ in which rotary-position data they count. The packed-word column uses the alternative cache-packing calculation. Each cell is for one fixed architecture. [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0010/results/full/memory.csv] [OBS:results_inbox/E-0021/results/selections.csv]

| Cap (GiB) | Arm | Repository | Rotary cache | Inverse frequency only | Packed word |
|---|---|---:|---:|---:|---:|
| 5.155 | Grid row 344 | +1,812,766 | −308,194 | +10,177,310 | −6,053,858 |
| 5.155 | Knapsack | +12,766 | −1,974,882 | +8,510,622 | −6,627,682 |
| 5.155 | `s0le` | +4,608,382 | +1,910,046 | +12,395,550 | +503,838 |
| 5.762 | Grid row 89 | +11,171,141 | +11,086,757 | +21,572,261 | +973,733 |
| 5.762 | Knapsack | +14,597 | −1,251,803 | +9,233,701 | −20,660,443 |
| 5.762 | `s0le` | +4,386,629 | +3,178,277 | +13,663,781 | −5,296,603 |

Repository accounting supports a three-arm comparison at both targets using the locked grid rows. The inverse-frequency-only recount also leaves all six fixed architectures eligible. Selecting the best grid under that alternative would require applying it to the entire archive. Under rotary-cache or packed-word accounting, changing the grid alone cannot make the primary comparisons feasible because the intact knapsack exceeds both caps. [OBS:E-0010] [OBS:E-0021] [INFER]

### Checks, deviations and alternative explanations

- **Known answers passed.** At a cap of 10,000 bytes, the historical rule chose the 10,001-byte row and the hard cap chose the 9,999-byte row. The tie, exact-cap winner, empty-set, decimal conversion and packing fixtures also passed. The archive contained 520 distinct architecture hashes, finite scores and integral repository byte counts. [OBS:results_inbox/E-0021/results/grid_cap_manifest.json]
- **The numerical execution report agrees with the raw selections.** The runner’s final check validated the selected fields against in-memory rows. The separate enumeration above and the match to all ten archived outcomes make a selection bug unlikely on this archive. The runner lacked an explicit architecture-shape check and did not abort on a false aggregate integrity flag, which limits assurances for new inputs. [OBS:results_inbox/E-0021/code/grid_cap_replay.py] [OBS:results_inbox/E-0021/audit_codex.md] [INFER]
- **Provenance supports reproduction of the outcomes.** Hashes identify the inputs and picker used in the replay. The available version history does not establish the exact November picker revision. Sampling variance cannot explain the discrepancies on this fixed archive. [OBS:results_inbox/E-0021/results/grid_cap_manifest.json] [OBS:results_inbox/E-0021/results/provenance_host.txt] [INFER]
- **The job completed within budgeted wall time.** A foreground one-budget smoke test preceded the full central processing unit (CPU) job. The submission wrapper timed out during cleanup after results were written. The adopted job recorded 1,027.21 seconds against the 1,800-second limit. Its charge of 0.285337 graphics processing unit (GPU) hours needs correction to zero. The auditor inspected the original job log, which the supplied snapshot omits. [OBS:results_inbox/E-0021/audit_codex.md] [OBS:results_inbox/E-0021/results/jobs.jsonl]
- **The revised figure passed audit.** It restores two clipped budgets and shows the signed score changes. The current experiment summary includes the completed result and figure. Selection was run once. [OBS:results_inbox/E-0021/audit.json] [OBS:results_inbox/E-0021/poc.md]

### Divergent contributions

**A — The hard cap can improve the stored calibration score.** At 5.155 GiB the replacement’s `J` rose from 0.042030 to 0.044205, and at 5.762 GiB it rose from 0.017105 to 0.017532. Across the ten exact historical labels it rose at eight and fell at 4.548 and 6.165 GiB. The old band excluded lower-memory rows, so the two candidate sets need not have the same minimum. Neither score change establishes a benchmark effect. [OBS:E-0021] [INFER]

**B — A common accounting convention has consequences for the intact baselines.** Checking their existing recounts was cheaper than rerunning selection and showed why reselecting only the 5.155 GiB grid would be insufficient under two conventions. The accounting table above carries that check into the proposed benchmark comparison. [OBS:E-0010] [OBS:E-0021] [INFER]

### Conflicts and dropped interpretations

Both analyses support the historical claim and engine call. The difference concerned whether row 344 could proceed to scoring. The zero-GPU baseline lookup resolves that question for the preregistered repository formula. Which allocations a future deployment cap should count remains open and can be specified before any verdict scores are inspected. [OBS:results_inbox/E-0021/prereg.md] [OBS:E-0010] [INFER]

The review removes three overstatements. The 163 eligible rows at 5.155 GiB were counted under the repository formula, so their number cannot be carried over to another formula. Row 89’s eligibility under every recount does not establish that it minimizes `J` under every recount. Finally, the archived matches corroborate historical selection, while the executor’s in-memory pass establishes internal consistency. [OBS:E-0021] [INFER]

## Open questions

We do not know how either replacement scores against the intact baselines. The cheapest check is an inventory of existing outputs for exact architecture, item, prompt, scoring and hardware matches. For missing outputs, time one item before estimating the execution budget. A deployment-memory comparison would additionally need a declared byte definition and a determination of whether all required intact arms qualify under it. [INFER]

## Ranked shortlist

1. **Prepare paired verdict scoring for rows 344 and 89 under repository accounting.** Freeze the identities and common formula before inspecting fresh outcomes. Report `json_kv`, `kilt_nq`, `kilt_triviaqa`, `kilt_hotpotqa`, `banking77` and `clinic150` separately at each primary budget, with generated tokens and decision logits. Keep historical-panel results separately labeled. The design and output inventory cost zero GPU-hours. [OBS:process/directives.md] [INFER]
2. **Carry the all-arm byte table into comparisons that use these baselines.** If a different formula is adopted, reapply the same first-minimum rule to all 520 rows at each affected cap and record any unavailable comparison involving an infeasible intact arm. This is CPU work and requires no fresh outcomes. [OBS:E-0010] [OBS:E-0021] [INFER]

This thread has no queued or pending experiment to cancel. [OBS:PROMPT.md]

## Knowledge updates

The review endorses supporting C-0073. C-0086 (primary grid feasibility depends on the recount) and C-0087 (hard-cap grid scores improve at two historical labels) record the two additional observations. [OBS:review.md] [OBS:E-0021]

```claims-jsonl
{"op":"update","id":"C-0073","status":"supported","evidence":[{"type":"log","ref":"context/codex_rounds/R13_review_by_codex.md"},{"type":"experiment","ref":"E-0021"}],"notes":"One audited enumeration reproduced all ten archived Qwen3-8B grid identities, stored calibration scores and historical band counts. Every archived pick exceeded its labeled repository cap, and the archived picks at 5.155 and 5.762 GiB also exceeded all three alternative recount caps. The same 520 rows supplied an eligible replacement at every charter cap under repository accounting.","source":"both"}
{"op":"add","id":"C-0086","kind":"observation","title":"Primary grid feasibility depends on recount","statement":"For Qwen3-8B at 16,384 tokens, grid row 344 fits the 5.155 GiB repository cap by 1,812,766 bytes and exceeds it under rotary-cache and packed-word accounting, whereas row 89 fits the 5.762 GiB cap under all four tested conventions.","status":"observed","evidence":[{"type":"experiment","ref":"E-0021"}],"parents":["C-0073"],"predictions":["Repeating the packed-word recount on the locked architectures gives signed slack of −6,053,858 bytes at 5.155 GiB and +973,733 bytes at 5.762 GiB."],"falsified_by":"A nonnegative packed-word slack for row 344 or a negative packed-word slack for row 89 using the same architecture hashes and formulas would overturn the reported eligibility difference.","source":"both"}
{"op":"add","id":"C-0087","kind":"observation","title":"Hard-cap grid scores improve at two labels","statement":"Across the ten exact historical Qwen3-8B budget labels, selecting the lowest stored calibration divergence under a hard cap lowered the score relative to the historical band at 4.548 and 6.165 GiB and raised it at the other eight labels.","status":"observed","evidence":[{"type":"experiment","ref":"E-0021"}],"parents":["C-0073"],"predictions":["Replaying both eligibility filters on the frozen 520-row archive yields exactly two negative hard-cap-minus-historical score differences among the ten shared labels."],"falsified_by":"A replay of the same scores and candidate order yielding a different set of labels with strictly negative score differences would contradict the observation.","source":"A"}
```

```threads
threads:
  - problem: C-0073
    key_hypothesis: null
    key_solution: null
    why: "The audited grid replacements make it possible to judge new search methods against both intact baselines under the same repository memory cap."
```

~~~brief
**What changed.** An audited replay found grid comparators that fit all ten repository memory caps, and an earlier recount confirms that all three comparison arms fit the two primary caps under that formula.

**Question.** Can the original Qwen3-8B grid supply fair comparators without using benchmark scores to choose them?

**Result.** E-0021 (the grid replay at 16,384 tokens) reproduced all ten archived choices. Every one exceeded its labeled cap. At 5.155 gibibytes, replacement row 344 fits by 1,812,766 bytes under the repository formula and exceeds the packed-word cap by 6,053,858 bytes. At 5.762 gibibytes, row 89 fits every tested convention.

**Why we think so.** A separate enumeration reproduced all 22 saved decisions. E-0010 (the audited baseline memory recount) confirms that the intact knapsack and existing search pick fit both repository caps. The knapsack exceeds both packed-word caps, so changing only the grid cannot yield that comparison.

**What would prove it wrong.** A same-formula recount placing an archived primary pick within its cap would overturn the overspend finding for that budget.

**Disagreements.** Both models support the replay result. The baseline lookup resolves whether the repository formula can be applied consistently at both primary targets.

**Next.** We do not know yet how the replacements score. Inventory matching outputs at zero graphics processing unit hours, then time one missing item to estimate the cost of paired six-task scoring.
~~~

~~~research-md
# Fair grid comparisons under a hard memory cap

## Problem

C-0073 (archived grid choices exceed their memory caps) affects comparisons of methods that allocate memory across model weights, the attention key and value cache, and pruning. At a fixed memory budget, each method needs a comparator that meets the same cap. The historical grid picker searched a band starting at the budget and extending 0.5% above it.

## What is established

E-0021 (the audited Qwen3-8B grid replay at 16,384 tokens) tested one frozen archive of 520 architectures. The saved picker reproduced all ten archived identities, stored calibration scores and historical band counts. All ten exceeded their labeled repository caps. At the two primary targets, the archived choices exceeded 5.155 and 5.762 gibibytes by 26,498,786 and 25,903,195 bytes, respectively. The replay supports C-0073. The available hashes identify the inputs and implementation that reproduced the choices. The exact historical software revision remains uncertain.

Selecting the first architecture with the lowest stored calibration divergence among rows within the cap produced an eligible comparator at every charter budget. C-0086 (primary grid feasibility depends on the recount) describes the difference between the two primary replacements. At 5.155 gibibytes, row 344 fits the repository cap by 1,812,766 bytes. Counting the rotary cache puts it 308,194 bytes over, and packed-word accounting puts it 6,053,858 bytes over. At 5.762 gibibytes, row 89 fits under all four formulas, with a smallest margin of 973,733 bytes.

E-0010 (the audited recount of the knapsack and existing search pick, called `s0le`) confirms that both intact arms fit both primary repository caps. Under packed-word accounting, the knapsack exceeds the respective caps by 6,627,682 and 20,660,443 bytes. The repository formula therefore supports a common three-arm comparison. A claim about deployed memory requires identifying which runtime allocations count toward its cap.

C-0087 (hard-cap grid scores improve at two historical labels) records a secondary result from the audited replay. The stored calibration score improved at 4.548 and 6.165 gibibytes and worsened at the other eight exact historical labels. Benchmark scores, generated tokens and decision logits remain unmeasured for the replacements in this replay.

## Current hypotheses

This thread tested a baseline problem and has no live search-mechanism hypothesis. Two related retrieval hypotheses remain hypothesized in the ledger. C-0055 (copy corruption after selecting the correct record) predicts a uniquely identifying correct prefix followed by a wrong suffix. C-0043 (different keys address the same physical record) predicts that errors follow a particular record after exchanging payloads and counterbalancing positions. Reconstructing one archived prompt and verifying its hash is the cheapest prerequisite for interpreting which record an output identifies. The grid replay gives neither hypothesis new evidence.

## Tried and dropped

A separate hypothesis about the historical picker duplicated the baseline problem. Replaying the saved picker directly answered the historical question. A uniform calibration-score penalty was also ruled out by the two historical labels at which the score improved.

## Open questions and next step

We do not know yet how the locked primary replacements score. Check existing outputs for matching architectures, items, prompts, scoring and hardware. Time one missing item to estimate the cost of scoring the remaining paired outputs. Report each of the six fresh tasks at each primary budget with generated tokens and decision logits, and report the historical panel separately. For any future comparison using a different memory formula, establish eligibility of the intact baselines and reselect from the full grid before examining verdict scores.
~~~

The proposal stage can now prepare a paired benchmark comparison under the audited repository cap. Repeating the registered selection would yield the same identities. Design and output inventory require zero GPU-hours, and execution cost depends on verified output coverage. [OBS:E-0021] [INFER]

```vote
next: P
focus: [C-0073]
reason: "The archived grid overspent both primary caps. Prepare paired benchmark scoring for the two locked replacements under the repository formula, which also admits the intact knapsack and existing search pick at both budgets."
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