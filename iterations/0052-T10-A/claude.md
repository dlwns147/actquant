# T10, iteration 52 (Stage A): analysis of E-0018 and E-0019

**Summary.** This thread had two finished experiments to analyse. E-0018 (do a position's own competitor tokens matter?) has no result. It was declared infeasible because no prose hidden states were archived, and its question depended on C-0039 surviving, which it did not. E-0019 (the corrected 4,096-token prose test of C-0039) ran with all five preregistered sanity tests passing. Its decision rule gives **KILL** on both document sets. At both target budgets the knapsack has *more* error than `s0le` along each position's answer-versus-competitor directions, not less. Projected error, total error and logit-scale error all point the same way at every budget. I am confident in this reading: the intervals exclude zero at both targets on both document sets, and 14 of 16 held-out documents agree in sign at each target. One caveat about the process: the bundle has no final `audit.json` or `verdict.json` for E-0019. So the engine's call could not be read, and the status changes below depend on E-0019's audit passing.

## Analysis

### E-0018 — own versus borrowed competitor spans (infeasible)
- **Prereg.** It compared each recipient prefix's projected error on its own five-competitor span with the same error projected on spans borrowed from matched same-document "donor" prefixes. It predicted that own-minus-donor (knapsack minus `s0le`) is negative at 5.155 and 5.762 GiB. Engine call: `audit.json` says `outcome: infeasible`, with 0 jobs and 0 GPU-hours. [OBS:results_inbox/E-0018/audit.json]
- **What blocked it.** The prereg allowed 0 GPU-hours. The only archived head-input states were E-0011's synthetic prompts, which have one position per prompt order and no documents. That gave 0 eligible prose documents and 0 recipients. [OBS:results_inbox/E-0018/results/input_inventory.json]
- **What it means now.** Prereg row 1 says: "the full sample meets the parent falsifier at either budget → apply the parent falsifier and stop the conditional test". E-0019 now meets that row. E-0018 should not be redesigned, because its parent is refuted (see below). [INFER]

### E-0019 — does decision-subspace error rank the knapsack correctly on prose?

**What was preregistered.** For each scored position, let e be the hidden-state error at the output-layer input (compressed minus FP16, after the final norm). V holds the 5 output-weight differences between the FP16 top-1 token and tokens 2–6. Then A = ‖Pe‖² is the error inside the span of V, T = ‖e‖² is the total error, and L = ‖Ve‖² is the error on the logit scale. Every contrast is knapsack minus `s0le`, paired over 16 documents with a 10,000-replicate whole-document bootstrap.
- **Win (C-0039 supported):** the upper bound of A is below 0 *and* the lower bound of T is above 0, at both 5.155 and 5.762 GiB.
- **Kill:** the lower bound of A is above 0 at either target.
- The bundle has no engine `verdict.json`. The analysis script applied the table mechanically and returned `KILL` for the held-out set (primary) and for the selection set (secondary). [OBS:results_inbox/E-0019/attempts/attempt-1/results/analysis.json]

**Raw numbers.** The table shows the held-out set (primary). Rows are knapsack minus `s0le`, as the mean of 16 paired documents with a 95% bootstrap interval. A and T are in squared hidden-state units.

| Budget (GiB) | Verdict macro, knapsack − s0le (historical) | A projected | T total | L logit-scale | J_ref | Top-1 change rate |
|---|---|---|---|---|---|---|
| 4.548 | −1.31 | +0.896 [+0.557, +1.232] | +386.9 [+311.4, +461.1] | +5.00 [+2.44, +7.95] | +0.0186 [+0.0159, +0.0213] | +2.95 pt [+2.21, +3.67] |
| **5.155** | **+0.87** | **+0.534 [+0.273, +0.772]** | +116.8 [+70.5, +171.3] | +3.64 [+2.66, +4.64] | +0.0038 [+0.0022, +0.0055] | +0.12 pt [−0.56, +0.87] |
| 5.357 | −0.74 | +0.124 [−0.148, +0.346] | +31.4 [+3.1, +59.5] | +0.80 [−0.09, +1.66] | +0.0010 [+0.0001, +0.0020] | +0.35 pt [−0.02, +0.71] |
| **5.762** | **+1.06** | **+0.503 [+0.225, +0.848]** | +37.9 [+17.4, +61.0] | +2.12 [+1.15, +3.15] | +0.0002 [−0.0006, +0.0010] | −0.32 pt [−0.84, +0.26] |

[OBS:results_inbox/E-0019/attempts/attempt-1/results/analysis.json]

The selection set (J's own 16 documents, secondary) gives the same signs. A is +0.835 [+0.537, +1.140] at 5.155 GiB and +0.240 [+0.113, +0.367] at 5.762 GiB. T is +89.5 [+48.8, +134.3] and +19.3 [+0.2, +37.1]. [OBS:results_inbox/E-0019/attempts/attempt-1/results/analysis.json]

**My recomputation from the per-document differences.** By hand from `per_doc_diff`:
- Held-out A at 5.155 GiB: the 16 values sum to 8.54, mean 0.534. Only 2 of 16 documents are negative (−0.15 and −0.82).
- Held-out A at 5.762 GiB: mean 0.503. 2 of 16 documents are negative (−0.12 and −0.03).
- Leave-one-out at 5.762 GiB: one document (id 5) contributes +2.29. Without it the mean is still +0.38.
- Selection set: 1 of 16 documents is negative at 5.155 GiB and 4 of 16 at 5.762 GiB, all four close to zero.

These match the reported means. The kill does not hinge on one document or on the bootstrap. I could not run my own bootstrap script, because execution needed approval, so the bootstrap intervals are the executor's. [OBS:results_inbox/E-0019/attempts/attempt-1/results/analysis.json] [INFER]

**Sanity and known-answer tests.**
1. FP16 against a repeat FP16 pass gave exactly 0 for A, T and L.
2. Isotropic noise gave A/T = 0.00119–0.00120, against 5/4096 = 0.00122, with |z| ≤ 0.81 over 3 seeds. Error placed inside the span gave a ratio of 1 ± 1e-14.
3. 512 positions per document matched the evaluator, with 0 gap-reconstruction violations.
4. Recomputed J was within 0.9% of the archived J for all 8 arms. For example, `s0le` at 5.155 GiB gave 0.04187 against an archived 0.04159.
5. The decision-table fixtures gave every intended outcome.

The J match shows the arms loaded are the archived configurations. [OBS:results_inbox/E-0019/attempts/attempt-1/results/analysis.json]

**Applying the rule as written.**
- Row 2 ("A interval resolved above 0 at either target") matches at both targets on both sets. So **C-0039 is refuted**.
- The same row says C-0071 is supported if A and T agree in sign at all four budgets. The point-estimate signs of A, T and L are all positive at all four budgets on both sets, and no budget has a resolved opposite sign. So **C-0071 is supported under the rule as written.**
- C-0072 has no budget where its condition applies, because A is never resolved below 0. [OBS:results_inbox/E-0019/attempts/attempt-1/results/analysis.json]

**A concern about the C-0071 rule, kept separate from its application.** Sign agreement between A and T for a single pair of arms is a low bar. It holds whenever both arms put a similar small fraction of their error into the competitor span. Here that fraction is about 0.33–0.41% for both arms, roughly 3 times the isotropic 0.12%. So "supported" should be read narrowly: for this pair on this prose, the projection did not reorder the arms relative to total error. It does not show that the projection never carries information beyond total error. [INFER]

### Deviations from the prereg and their impact
1. All 9 passes ran in one job per document set instead of 9 jobs. Each arm was still its own evaluator pass. No impact. [OBS:results_inbox/E-0019/attempts/attempt-1/exec_report.md]
2. J was recorded in two forms (against the dense FP16 model and against FP16 through the same cache path). Sanity test 4 used the matching archive for each. No impact on A, T or L.
3. Two smoke attempts crashed on probe bugs (a gradient-carrying tensor and an undefined `nd`). They were fixed, and the third smoke run passed. Their GPU time is counted (0.30 GPU-hours in total). No impact.
4. The CPU analysis (about 2 minutes) ran on the head node, not through the job command. This breaks the operations rule against work on the login node. It is minor and does not affect the results, but it is recorded.
5. The permitted-pool upper bound was not computed. That is correct, because it belonged only to the PROMOTE branch.

**Exec report against raw data.** The report's tables match `analysis.json` exactly. One small inaccuracy: the report lists `results/raw/` as present, but `RAW_MOVED.txt` says the 1.5 GB of arrays were moved to `/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0019/attempt-1/raw`. [OBS:results_inbox/E-0019/attempts/attempt-1/results/RAW_MOVED.txt]

### Alternative explanations for the kill
| Alternative | Strength | Why |
|---|---|---|
| Pipeline bug or wrong arms | Weak | All 5 sanity tests passed. J reproduces the archive within 0.9% for every arm, and FP16 repeated against itself gives exactly 0. |
| Document-sampling noise | Weak | Both target intervals exclude 0 on two disjoint 16-document sets, with 14 of 16 held-out documents agreeing in sign. |
| The competitor rank (top-6) is the wrong span | Weak | The archived top-two gap error (C-0065, rank 1) also favoured `s0le`. Rank 1 and rank 5 agree. [OBS:knowledge/INDEX.md] |
| Prose is the wrong domain, and the mechanism lives at task decision positions | Weak for C-0039 as a metric | The synthetic task-prompt test E-0011 was also adverse (C-0064: the knapsack had lower total error and no resolved projected advantage). Neither domain shows the predicted pattern of lower A with higher T. [OBS:knowledge/INDEX.md] |
| 4,096 tokens is too short, and the knapsack's advantage appears only at the 16K benchmark length | Open, untested | J and this probe both use 4,096 tokens, while the benchmarks use 16K. This is the parked C-0063 (knapsack error grows more slowly with context), which is a different hypothesis from C-0039. [SPEC] |

### New observations
- **The knapsack has more prose error on every reading, at every budget.** On both document sets the knapsack's A, T and L are higher than `s0le`'s at all four budgets, and TR (the trace reading) is resolved higher at all four. The size of the knapsack's excess does not follow the benchmark sign:
  - T excess: +387 at 4.548 GiB (knapsack loses the macro), +117 at 5.155 (wins), +31 at 5.357 (loses), +38 at 5.762 (wins).
  - This adds an audited-run instance to the charter's record that fidelity-to-FP16 readings on prose rank the knapsack below `s0le`.
  - [OBS:results_inbox/E-0019/attempts/attempt-1/results/analysis.json]
- **At the target budgets the knapsack puts a larger share of its error in the decision subspace.**
  - Pooled A/T, knapsack against `s0le`: 0.00363 vs 0.00355 at 5.155 GiB and 0.00409 vs 0.00357 at 5.762 GiB on the held-out set. On the selection set: 0.00364 vs 0.00331 and 0.00353 vs 0.00329.
  - At 4.548 GiB the order reverses on both sets: 0.00388 vs 0.00406, and 0.00387 vs 0.00397.
  - This is the opposite of "protection". No interval was computed for the ratio, so it is descriptive only.
  - [OBS:results_inbox/E-0019/attempts/attempt-1/results/analysis.json]
- **Top-1 change rate follows the budget ordering, but this metric is already in the graveyard.**
  - The difference in prose top-1 change rate (knapsack minus `s0le`, held-out) is +2.95, +0.12, +0.35 and −0.32 points at 4.548, 5.155, 5.357 and 5.762 GiB.
  - These four values are in exactly the inverse rank order of the historical macro differences: −1.31, +0.87, −0.74, +1.06. The selection set gives the same order.
  - Top-1 flips on prose are already closed in the graveyard: G-0001 (a family of J reweightings, with a flip screen at 0.750 pairwise accuracy against J's 0.781) and G-0057 (argmax-flip controls failed).
  - Four budgets with one arm pair give 1 in 24 odds of a perfect rank match by chance. The two document sets are not independent, because they share the arms. And the target-budget intervals contain zero.
  - I record this pattern only. I do **not** propose reviving top-1 flips, because no `revive_if` condition (a new mechanism with a differing prediction) is met. [OBS:knowledge/graveyard.jsonl] [INFER]

## Open questions
- **Does any decision-subspace or fidelity reading reorder the arms at 16K tokens rather than 4,096?** We don't know yet. The cheapest check is the same probe at 16K on 4 documents, about 1–2 L40S GPU-hours. It belongs to C-0063 (parked) or to the main thread's S2, not to this thread. A total-error-by-length reading also risks counting as a J "length" variant, so the scout should check scope first. [SPEC]
- **Was E-0019 formally audited?** The bundle holds only the round-0 crash feedback. The engine should confirm the audit before applying the refuted and supported statuses.

## Ranked shortlist
1. **Close T10.** C-0039 is refuted by its preregistered kill row on two document sets. Its conditional follow-ups C-0057 to C-0063 and C-0072 lose their premise.
2. **Hand C-0080 and C-0081 to the main thread's S2 as context.** They add audited-run evidence that prose-fidelity readings, including decision-subspace projection, cannot explain the knapsack's wins. That favours the search-space, generator or length directions over new prose readings.

## Knowledge updates

```claims-jsonl
{"op":"update","id":"C-0039","status":"refuted","evidence":[{"type":"experiment","ref":"E-0019"}],"notes":"Iteration 52 (A): E-0019 met the preregistered kill row. On 16 held-out gov_report documents (4,096 tokens, J evaluator positions), knapsack-minus-s0le projected error onto each position's five answer-minus-competitor directions was +0.534 [+0.273,+0.772] at 5.155 GiB and +0.503 [+0.225,+0.848] at 5.762 GiB, with total error also higher; J's 16 selection documents gave the same signs. All five sanity tests passed. Applies only if E-0019's audit passed (no audit.json in the bundle)."}
{"op":"update","id":"C-0071","status":"supported","evidence":[{"type":"experiment","ref":"E-0019"}],"notes":"Iteration 52 (A): by the E-0019 decision rule as written, projected, total and logit-scale knapsack-minus-s0le differences on Qwen3-8B 4,096-token prose had the same positive sign at 4.548, 5.155, 5.357 and 5.762 GiB on both 16-document sets, with no resolved opposite sign. Scope is narrow: sign agreement for one arm pair is a weak test, and both arms place about 0.33-0.41 percent of error energy in the span (about three times isotropic), so this does not show the projection never carries information beyond total error."}
{"op":"update","id":"C-0072","status":"open","notes":"Iteration 52 (A): untestable for the knapsack-s0le pair because E-0019 found no budget where projected error was resolved lower for the knapsack; proposed for the graveyard together with C-0039."}
{"op":"add","id":"C-0080","kind":"observation","title":"Knapsack worse on every prose error reading","statement":"On Qwen3-8B 4,096-token gov_report prose (16 held-out and 16 selection documents), the knapsack configuration has higher final-hidden-state error than s0le in total energy, competitor-subspace energy, logit-scale competitor energy and trace reading at every budget from 4.548 to 5.762 GiB, and the size of this excess (total-energy excess +387, +117, +31, +38 at 4.548, 5.155, 5.357, 5.762 GiB) does not follow the sign of the historical benchmark difference (-1.31, +0.87, -0.74, +1.06 macro points).","status":"observed","evidence":[{"type":"experiment","ref":"E-0019"}],"parents":["C-0039"],"predictions":["A 4,096-token prose hidden-state error reading of any kind ranks s0le above the knapsack at 5.155 and 5.762 GiB."],"falsified_by":"A replication on fresh gov_report documents at 4,096 tokens gives a knapsack-minus-s0le total-energy interval wholly below zero at 5.155 or 5.762 GiB.","source":"A"}
{"op":"add","id":"C-0081","kind":"observation","title":"Knapsack concentrates more error on competitor directions","statement":"On Qwen3-8B 4,096-token gov_report prose, the pooled ratio of competitor-subspace error energy to total error energy is higher for the knapsack than for s0le at 5.155 GiB (0.00363 vs 0.00355 held-out, 0.00364 vs 0.00331 selection) and 5.762 GiB (0.00409 vs 0.00357, 0.00353 vs 0.00329) and lower at 4.548 GiB, so at the budgets where the knapsack wins it puts relatively more, not less, of its error on answer-separating directions; no interval was computed for the ratio.","status":"observed","evidence":[{"type":"experiment","ref":"E-0019"}],"parents":["C-0039"],"predictions":["A document-bootstrap interval on the knapsack-minus-s0le ratio difference at 5.762 GiB excludes zero on the positive side."],"falsified_by":"A paired document-bootstrap 95 percent interval of the ratio difference at 5.155 or 5.762 GiB lies wholly below zero.","source":"A"}
```

```graveyard-jsonl
{"claim_ids":["C-0039","C-0072"],"summary":"Benchmark-free search metric that scores a compressed Qwen3-8B configuration by its final-hidden-state error energy projected onto each position's answer-minus-competitor unembedding directions, predicting that the knapsack wins at 5.155 and 5.762 GiB because its larger total error avoids those directions; C-0072 (projected and logit-scale orderings disagree) was its conditional control.","reason":"In E-0019 on 16 held-out 4,096-token gov_report documents, the knapsack-minus-s0le projected error was resolved above zero at 5.155 GiB (+0.534, interval +0.273 to +0.772) and 5.762 GiB (+0.503, +0.225 to +0.848), meeting the preregistered kill row, with the same signs on J's 16 selection documents; the earlier synthetic-prompt test E-0011 was also adverse, so the metric ranks the knapsack wrongly on both prose and task prompts, and C-0072 never had a budget where its premise held.","revive_if":"A measurement at the benchmark context length (16K tokens) or at scored benchmark decision positions on non-verdict items shows the knapsack's projected error resolved below s0le's at both 5.155 and 5.762 GiB while its total error is resolved higher."}
{"claim_ids":["C-0057","C-0058","C-0059","C-0060","C-0061","C-0062","C-0063"],"summary":"Follow-up hypotheses explaining where the knapsack's supposed protection of answer-separating hidden-state directions comes from: protection of the current competitors, of the leading token, of shared plausible tokens, confidence strata, document sampling noise, extreme observations, and slower error growth with context.","reason":"All seven were parked on the condition that the parent C-0039 (knapsack has lower competitor-subspace error at 5.155 and 5.762 GiB) holds on prose; E-0019 refuted the parent at both budgets on two 16-document sets, and the own-versus-borrowed contrast E-0018 was infeasible with no prose states archived.","revive_if":"C-0039 is revived under its own revive_if condition; C-0063 (slower knapsack error growth with context) may instead be revived independently by a stated theory of length-dependent error growth that predicts a knapsack-favouring reversal at 16K tokens, checked first against the J length-variant exclusion in the charter."}
```

No literature searches were run in this stage, so there are no `refs-jsonl`, `searches-jsonl` or `matrix-csv` blocks. No experiments of this thread are queued (`experiment_queue.queued` and `mine_pending` are empty), so there is nothing to cancel.

```threads
threads:
  - problem: C-0011
    key_hypothesis: C-0038
    key_solution: null
    why: "With the decision-subspace metric refuted, the deciding question is whether any knapsack-independent configuration that spends the budget beats the knapsack at all, which the uniform-sample test of C-0038 answers."
```

~~~brief
**What changed.** The idea that the knapsack wins because its compression error avoids the directions that decide the next token is refuted on prose. This thread can close.
**Question.** On 4,096-token report documents, is the knapsack's hidden-state error smaller than that of the divergence-search pick (called `s0le`) along each position's answer-versus-competitor directions, at 5.155 and 5.762 gibibytes (GiB)?
**Result.** No. It is larger at both budgets: +0.53 (interval +0.27 to +0.77) at 5.155 GiB and +0.50 (+0.23 to +0.85) at 5.762 GiB, on 16 held-out documents. A second set of 16 documents agrees. The knapsack's total error, logit-scale error and divergence are also higher, at every budget, including the two budgets where it wins on benchmarks. At those budgets it even puts a slightly larger share of its error on the deciding directions. The follow-up test E-0018 had no data to run on and is now moot.
**Why we think so.** Tested by an experiment whose five preregistered sanity checks all passed. The formal audit record was not in this bundle, so the status change waits on it.
**What would prove it wrong.** The same measurement at the 16K benchmark length, or at real answer positions, showing the knapsack's projected error lower at both budgets.
**Disagreements.** None yet. The reviewing model forms its own verdict at this gate.
**Next.** Close this thread, about 0 GPU-hours. The main question moves to whether any non-knapsack configuration can beat the knapsack (the uniform-sample test).
~~~

~~~research-md
# Decision-subspace error as a search metric (thread T10) — research overview
## Problem
We want a benchmark-free metric that picks weight precision, key/value cache precision and ThinK pruning for Qwen3-8B at 16K context, beating both a knapsack search and a grid at equal memory. The knapsack beats `s0le` (the pick of a search that minimizes prose divergence from the 16-bit model, called J) by 0.87 eight-family macro points at 5.155 gibibytes (GiB) and by 1.06 at 5.762 GiB. It loses by 1.31 at 4.548 GiB and by 0.74 at 5.357 GiB. Every prose fidelity reading tried before this thread ranked the knapsack worse at the two winning budgets. This thread tested one theory-derived escape. C-0039 proposed that the knapsack's larger total error avoids the hidden-state directions that separate each position's top answer from its competitors (differences of output-layer weight rows), so a metric that counts only error in that subspace would rank it correctly.
## What is established
- **C-0039 is refuted, pending confirmation of the audit.** E-0019 captured final hidden states at the J evaluator's 512 scored positions on 4,096-token gov_report documents for the 16-bit model, the knapsack and `s0le` at four budgets. The knapsack's subspace error was higher, not lower: +0.53 (95% interval +0.27 to +0.77) at 5.155 GiB and +0.50 (+0.23 to +0.85) at 5.762 GiB on 16 held-out documents. J's own 16 documents agreed. All five sanity checks passed, and J was reproduced within 0.9% of the archive.
- **C-0071 (subspace error tracks total error) holds for this pair.** Subspace, total and logit-scale error all had the same sign at every budget. This is a weak test, because both arms put a similar small share of error in the subspace.
- **Observation C-0080 (tested by the same run).** The knapsack has more prose error on every reading at every budget. The size of its excess does not follow the benchmark sign.
- **Observation C-0081 (tested by the same run, descriptive only).** At the winning budgets the knapsack puts a slightly larger share of its error on the competitor directions, the opposite of protection.
- **Earlier synthetic test E-0011 (C-0064, from an audited experiment).** On synthetic task prompts the predicted pattern also failed.
## Current hypotheses
None remain in this thread. The question of whether any configuration independent of the knapsack can beat it is the key open hypothesis, C-0038. It belongs to another thread, whose uniform-sample test has been redesigned.
## Tried and dropped
- C-0039 (decision-subspace error metric) and C-0072 (subspace and logit-scale orderings disagree): refuted, and C-0072's premise never occurred.
- C-0057 to C-0063 (explanations of where the protection comes from): they depended on C-0039 and are dropped with it. C-0063 (knapsack error grows more slowly with context) may return on its own if a length theory predicts a reversal at 16K.
- E-0018 (own versus borrowed competitor spans): infeasible because no prose states had been archived, and now moot.
- Prose top-1 flip rate happened to order the four budgets like the benchmarks in E-0019. It was closed earlier (graveyard G-0001 and G-0057) and is not re-proposed.
## Open questions and next step
Could the ordering change at the 16K benchmark length? We don't know yet. The cheapest check is the same probe at 16K on four documents, about 1–2 GPU-hours, but it belongs to the main thread's problem search, and the charter's exclusion of J length variants has to be checked first. Next step for this thread: close it.
~~~

## Vote

Both target-budget intervals for projected error are resolved above zero on two independent document sets, which meets the preregistered kill row. Every child hypothesis was conditional on the parent, and E-0018 has no data and nothing left to answer. A larger run cannot change a resolved opposite sign, so there is no HOLD case for more compute. The only remaining alternative is the 16K length question. It is a different hypothesis (C-0063, slower error growth with context), and the scout should take it up in the main thread rather than this thread redesigning. So this thread stops. The refuted status of C-0039 and the supported status of C-0071 apply at this gate only if the reviewer agrees and E-0019's audit is confirmed.

```vote
next: STOP
focus: [C-0039, C-0071]
reason: "C-0039 (knapsack error avoids answer-separating directions) is refuted on prose by E-0019 at both target budgets on two 16-document sets, its follow-ups C-0057 to C-0063 and C-0072 lose their premise, and E-0018 had no data; close this thread and leave the 16K-length question to the main thread's problem search."
est_cost_gpu_h: 0
unresolved_fatal: []
kill: [C-0039, C-0072, C-0057, C-0058, C-0059, C-0060, C-0061, C-0062, C-0063]
park: []
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: low
escalate: false
escalate_reason: ""
```