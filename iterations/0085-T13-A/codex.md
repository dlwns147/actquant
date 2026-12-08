E-0025 (the held-out test of task-specific compression allocations) meets its preregistered **KILL** criterion. At 5.762 gibibytes (GiB), selecting a separate allocation for each task gained 4.00 percentage points on the selection questions, then scored 3.00 points below the common allocation on held-out questions. The approximate 95% interval, [−6.26, +0.26] points, excludes the predicted +2-point gain but leaves the sign of a small effect unresolved. I propose refuting C-0096 (practical transfer for these locked choices) and keeping C-0094 (what limits fixed-cost joint compression search) open. [OBS:E-0025] [INFER]

## Analysis

### Decision and independent reconstruction

The test used Qwen3-8B at 16,384 tokens, one frozen pool of 20 allocations per memory cap, and one greedy decoding run per allocation. Within each of six equally weighted tasks, 50 question clusters selected the allocations and 50 disjoint clusters judged them. The common rule maximized mean selection score across tasks. The task-specific rule maximized each task’s selection score separately. Both used manifest order to break ties. The intact knapsack allocation served as a measured baseline. There are no replicate seeds from which to estimate between-run or between-pool spread. [OBS:results_inbox/E-0025/prereg.md] [OBS:results_inbox/E-0025/results/analysis/summary.json]

The locked rule promotes if the valid primary 95% lower bound is at least +2 points, kills if the upper bound is strictly below +2, and holds otherwise, including on invalid alignment, decoding, or variance. I recovered the selected identities from the draw-score table and recomputed the task means and stratified standard errors from the paired cluster rows. At 5.762 GiB the six task differences sum to −18 points, giving a mean of −3.00 and a standard error of 1.65. The Welch–Satterthwaite interval has 190.7 degrees of freedom. Its upper bound of +0.26 gives `win_flag=0` and `kill_flag=1`, matching the engine. [OBS:results_inbox/E-0025/results/analysis/all_draws_task_scores.csv] [OBS:results_inbox/E-0025/results/per_unit.jsonl] [OBS:results_inbox/E-0025/verdict.json]

All estimates below are equally weighted six-task differences in percentage points. The spread is the standard error across held-out question clusters, conditional on the locked choices. The secondary intervals are pointwise. [OBS:E-0025]

| Cap (GiB) | Held-out contrast | Mean ± standard error | Approximate 95% interval |
|---|---|---:|---:|
| 5.762 | Task-specific minus common, primary | −3.00 ± 1.65 | [−6.26, +0.26] |
| 5.762 | Task-specific minus knapsack | −6.00 ± 1.79 | [−9.53, −2.47] |
| 5.762 | Common minus knapsack | −3.00 ± 1.82 | [−6.59, +0.59] |
| 5.155 | Task-specific minus common | +0.33 ± 1.91 | [−3.44, +4.11] |
| 5.155 | Task-specific minus knapsack | −14.00 ± 2.41 | [−18.75, −9.25] |
| 5.155 | Common minus knapsack | −14.33 ± 2.42 | [−19.09, −9.58] |

At 5.155 GiB, the selection advantage was +8.00 points. Both selection gains are descriptive because the same questions chose the winners. The 5.155 GiB held-out interval includes +2 and has no registered decision row. Neither common choice demonstrates positive headroom over knapsack. The other eight caps and a fresh comparison against grid were outside this experiment. [OBS:E-0025]

### Which tasks changed the result?

Each score cell gives held-out percentages for **task-specific / common / knapsack**, in that order, on 50 paired clusters. Draw numbers are zero-based indices within each cap. The common draws were 13 at 5.762 GiB and 05 at 5.155 GiB. [OBS:results_inbox/E-0025/results/analysis/summary.json]

| Task | 5.762 GiB task draw | Scores (%) | Task-specific minus common (points) | 5.155 GiB task draw | Scores (%) | Task-specific minus common (points) |
|---|---:|---:|---:|---:|---:|---:|
| `json_kv` | 13 | 90 / 90 / 100 | 0 | 05 | 72 / 72 / 98 | 0 |
| `kilt_nq` | 09 | 46 / 58 / 54 | −12 | 05 | 30 / 30 / 50 | 0 |
| `kilt_triviaqa` | 02 | 78 / 84 / 80 | −6 | 01 | 52 / 62 / 76 | −10 |
| `kilt_hotpotqa` | 08 | 36 / 34 / 46 | +2 | 08 | 32 / 28 / 38 | +4 |
| `icl_banking77` | 10 | 88 / 90 / 86 | −2 | 04 | 82 / 80 / 88 | +2 |
| `icl_clinic150` | 09 | 90 / 90 / 98 | 0 | 04 | 88 / 82 / 90 | +6 |

At the primary cap, Natural Questions and TriviaQA account for the full net loss after the other four task differences cancel. Key-value retrieval contributes zero to the specialization contrast because both rules picked the same draw. At 5.762 GiB, draws 13 and 15 tied on key-value retrieval. At 5.155 GiB, draws 05, 07, 10, 12, and 19 tied on Natural Questions, and 04, 12, and 16 tied on Clinic150. Both common winners were unique. [OBS:results_inbox/E-0025/results/analysis/all_draws_task_scores.csv]

The saved outputs show concrete changes in answer identity. On one primary-cap Natural Questions item, the task-specific draw began with token 576 and answered “The executive branch…”, scoring zero. The common draw began with token 7992 and answered “Congress”, scoring one. At 5.155 GiB, the task-specific TriviaQA draw answered “Cobalt” for atomic number one, while the common draw answered “Hydrogen”. Each first token was its arm’s listed top token. These examples explain individual score changes. They cannot establish a compression mechanism. [OBS:results_inbox/E-0025/results/analysis/discordant_heldout.jsonl] [INFER]

At 5.762 GiB, the shared key-value draw had two partial-copy failures and three no-overlap failures among 50 outputs. On Banking77, the task-specific draw produced five wrong valid labels and one invalid label among 50, compared with four and one for the common draw. These diagnostic categories use overlap and panel-observed labels as proxies. The primary calculation uses the official scores. [OBS:results_inbox/E-0025/results/analysis/summary.json] [OBS:results_inbox/E-0025/exec_report.md]

### Validity, deviations, and rival explanations

- **Known answers passed.** The synthetic fixture recovered a common score of 2, a task-specific score of 6, and a gap of 4 points. Identical draws gave zero and HOLD. Reversing only the held-out scores gave −4 points. Independent win, kill, and hold fixtures passed, as did checks for duplicate or missing rows, scoring and identity mismatches, memory violations, and disjoint splits. The successful real-item smoke test gave equal scores and 100 generated tokens for both arms. [OBS:results_inbox/E-0025/results/analysis/selftest.json] [OBS:results_inbox/E-0025/results/logs_oneitem.txt]
- **The decoding correction determined validity.** The first implementation required the generated token to be *first in the stored ordering*. It invalidated every held-out contrast, which would give HOLD. Across the panel, 132 first tokens differed from the first listed token while tying its maximum stored bfloat16 logit. The audit verified exact ties in all three affected primary rows. Accepting any maximizing token is consistent with greedy decoding. The revised check rejects a genuinely lower-logit token. The change came after results were visible and changed HOLD to KILL with identical scores and interval endpoints. The executor overstated its initial effect: the 5.762 GiB **selection** contrast remained valid even under the original check. [OBS:results_inbox/E-0025/results/strict_check_v1/summary_strict_first_token.json] [OBS:results_inbox/E-0025/audit_codex.md] [INFER]
- **Other deviations have limited impact.** The reader fixed previously unspecified serialization details for answer hashes and salted split keys. The first smoke attempt failed before scoring because the reader was missing. The scheduler charged 0.030556 graphics processing unit (GPU) hours against a zero-GPU budget, despite the executor’s zero-use description. The successful retry and analyses used central processing units. Figure revisions changed presentation only. The audit passed on its second round, although the bundle omits some job logs inspected in the original directory and the generated overview retains stale run-status text. [OBS:results_inbox/E-0025/audit.json] [OBS:results_inbox/E-0025/audit_codex.md]
- **Ranking noise is plausible, but its contribution is unidentified.** Maximizing over 20 scores separately per task gives six opportunities to select favorable question noise. The loss of selection-half gains at both caps fits that explanation. One pool and one split cannot separate selection noise from weak genuine specialization or establish how often a newly selected set would transfer. A scoring bug is a weaker explanation given the fixtures, audit, and paired-row reconstruction. E-0022 (the audited band-uniform sampling trial) also found that even the optimistic per-task best scores on the full panel averaged below knapsack at both caps. Because E-0025 reuses that panel, the two readings provide complementary diagnostics from the same data. [OBS:E-0025] [OBS:knowledge/claims.jsonl] [INFER]

## Open questions

Do structured proposals place a competitive **single** allocation within reach at the same full-document evaluation budget? Neither selected common draw established such headroom. The upstream uniform trial found zero of 40 draws reached knapsack, while a previously structured pick scored within about one point. The cheapest next step is to design a benchmark-free, equal-cost comparison of proposal distributions and verify the remaining fresh-question inventory before assigning GPU time. A fresh independent pool would be needed to estimate how often specialization transfers. Repartitioning this panel would answer a different question from the locked primary test. [OBS:process/directives.md] [OBS:E-0025] [INFER]

## Ranked shortlist

1. **Return to proposal design for C-0094.** Prioritize candidate coverage at fixed cost. A comparison with matched evaluation budgets and locked common picks can test whether structured proposals improve downstream quality. The current data give no common winner over knapsack to motivate refining a selector for this pool. [OBS:E-0025] [INFER]
2. **Close C-0096 for the locked choices, subject to independent gate agreement.** The registered upper-bound condition was met. No larger run is needed to decide this claim, and there are no queued experiments belonging to this thread to cancel. [OBS:results_inbox/E-0025/verdict.json] [OBS:PROMPT.md]

## Knowledge updates

```claims-jsonl
{"op":"update","id":"C-0096","status":"refuted","evidence":[{"type":"experiment","ref":"E-0025"}],"notes":"For the locked choices from 20 Qwen3-8B allocations at 5.762 GiB and 16,384 tokens, the held-out task-specific advantage over the common allocation was −3.00 percentage points, with a valid approximate 95% interval of [−6.26, +0.26]. The upper bound refutes the registered +2-point transfer prediction for these choices.","source":"A"}
{"op":"add","id":"C-0112","kind":"observation","title":"Selection gains shrink on held-out questions","statement":"For one frozen Qwen3-8B pool of 20 allocations per cap at 16,384 tokens, the equally weighted six-task advantage of separate task winners over a common winner fell from +4.00 selection points to −3.00 held-out points at 5.762 GiB and from +8.00 to +0.33 points at 5.155 GiB.","status":"observed","evidence":[{"type":"experiment","ref":"E-0025"}],"parents":["C-0096"],"predictions":["Replaying manifest-order selection on the fixed 50-cluster halves and scoring the disjoint 50-cluster halves recovers selection-to-holdout drops of 7.00 and 7.67 percentage points at 5.762 and 5.155 GiB, respectively, to two decimal places."],"falsified_by":"An aligned replay with the locked split, official scores, equal task weights, and manifest tie order yields a different selection-to-holdout drop at either cap after rounding to two decimal places.","source":"A"}
```

```graveyard-jsonl
{"claim_ids":["C-0096"],"summary":"Selecting separate six-task winners from a frozen 20-allocation pool on 50 questions per task was predicted to transfer at least two percentage points over the common winner at 5.762 GiB.","reason":"The audited held-out six-task advantage was −3.00 percentage points, and its approximate 95% upper bound of +0.26 fell below the registered +2-point threshold.","revive_if":"Reopen the conclusion about the original locked choices only if an audited correction to scoring, alignment, or decoding removes the valid upper bound below +2 points. A separately preregistered claim about a different pool requires independent held-out evidence."}
```

```threads
threads:
  - problem: C-0094
    key_hypothesis: C-0096
    key_solution: null
    why: "The failed prediction of practical transfer from per-task winners directs the next fixed-cost search comparison toward candidate coverage."
```

~~~brief
**What changed.** E-0025 (the held-out allocation test) ruled out the predicted two-percentage-point benefit of choosing a separate compression allocation per task for the tested pool at 5.762 gibibytes.

**Question.** If each task chooses its own winner from 20 allocations, does its apparent advantage over one shared winner survive on new questions?

**Result.** Across six tasks, a 4.00-point selection advantage became a 3.00-point held-out deficit. The approximate 95% interval ran from −6.26 to +0.26 points. At 5.155 gibibytes, an 8.00-point selection gain shrank to +0.33 points, with greater uncertainty.

**Why we think so.** An audited experiment compared the locked choices on 50 disjoint question clusters per task, using one frozen pool and one greedy run per allocation. The audit verified that exact ties in first-token scores were valid greedy outputs. Accepting those ties changed the decision from inconclusive to decisive without changing any benchmark score.

**What would prove it wrong.** A verified scoring or alignment correction that raises the primary upper bound to +2 points or invalidates the interval would remove the refutation.

**Disagreements.** The independent claim-status review is pending.

**Next.** We do not know yet whether structured proposals can reach stronger common allocations. Design an equal-cost coverage test and verify fresh-question availability, at zero additional graphics processing unit hours for planning.
~~~

~~~research-md
# What limits fixed-cost joint compression search?

## Problem

C-0094 (what limits fixed-cost joint compression search) asks why an allocation search misses downstream quality under a hard memory cap. It may generate too few competitive choices, choose inconsistently across calibration documents, or consistently prefer a weaker choice. The goal is a benchmark-free way to allocate weight precision, key and value cache precision and grouping, and channel pruning that beats intact grid and knapsack at equal memory.

## What is established

E-0021 (audited hard-cap grid replay) identified the winners of one 520-configuration Qwen3-8B grid at 16,384 tokens. Its runner-ups used 46,661,632 fewer bytes at 5.155 gibibytes and 16,850,848 fewer bytes at 5.762 gibibytes than the respective winners. Their downstream scores remain unknown.

E-0023 (audited intact-baseline comparison) supports C-0088 (unresolved grid-versus-knapsack ordering). With 100 paired question clusters per task across six tasks and one greedy run per allocation, grid minus knapsack averaged −0.33 percentage points at 5.155 gibibytes and +0.50 at 5.762 gibibytes. Both intervals included zero.

E-0024 (audited sample-size planning) established C-0095 (conditional trial size from archived variance). Under the archived variances and a normal approximation, a locked comparison needs 423 and 221 independent clusters per task at the respective caps for at least 80% planned joint power to detect a true two-point lead over both baselines. Doubling the variances raises the requirements to 846 and 442.

E-0022 (audited band-uniform sampling) found that none of 40 draws reached knapsack across the two caps. E-0025 (audited task-specific transfer test) reused the first panel. At each cap, 50 clusters per task selected one common winner and separate task winners, and 50 disjoint clusters judged the choices. At 5.762 gibibytes the task-specific choices gained 4.00 percentage points during selection and lost 3.00 on held-out questions. The approximate 95% interval was [−6.26, +0.26]. Natural Questions and TriviaQA accounted for the net loss. At 5.155 gibibytes, the corresponding gains were +8.00 and +0.33 points, with a held-out interval of [−3.44, +4.11]. Neither common choice had a positive lower bound against knapsack.

## Current hypotheses

C-0096 (task-specific allocation gains transfer) remains hypothesized in the incoming ledger. The audited experiment met its preregistered refutation criterion for the locked choices at 5.762 gibibytes. Independent claim-status review is pending. The experiment used one pool and one decoding run per allocation, so recurrence across new pools is unknown.

C-0032 (calibration draw changes paired advantage) remains hypothesized in another thread. Stable calibration misordering would require a repeatable preference across disjoint full-document calibration panels and a loss to a locked rival on fresh downstream questions. Neither mechanism was tested by choosing winners on labeled benchmark questions.

## Tried and dropped

The tested task-specific selection rule failed its practical transfer prediction. Earlier work closed uncertainty-band tiebreaking and a held-out calibration winner’s-curse test. A two-runner-up comparison was withdrawn because a reversal in two pairs would leave its cause unresolved. Cross-cap compatibility and output-failure counts remain supporting diagnostics.

## Open questions and next step

We do not know yet whether a structured candidate generator reaches a stronger common allocation at fixed cost. Uniform sampling measured the bulk of the space and left the competitive tail unresolved. The cheapest next step is to design a matched-cost proposal comparison, check the fresh-question inventory, and lock the benchmark-free choices before downstream evaluation. This planning requires no additional graphics processing unit hours.
~~~

The primary experiment settled its registered claim. The broader problem remains open, and the upstream sampling result makes candidate coverage the next uncertainty worth testing. [OBS:E-0025] [OBS:process/directives.md] [INFER]

```vote
next: P
focus: [C-0094]
reason: "C-0094 (what limits fixed-cost joint compression search) should next test candidate coverage because the locked per-task choices failed their practical transfer prediction and neither common choice demonstrated a lead over knapsack."
est_cost_gpu_h: 0
unresolved_fatal: []
kill: [C-0096]
park: []
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: normal
escalate: false
escalate_reason: ""
```