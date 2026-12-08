# T10, iteration 52 (Stage A, gate response): final analysis of E-0018 and E-0019

**Summary.** The reviewing model reached the same verdicts as my draft on its own. E-0019 (the corrected 4,096-token prose test of the decision-subspace metric C-0039) meets its preregistered **KILL** row at both target budgets. C-0071 (projected error only tracks total error) is supported under the rule as written. C-0072 (projected and logit-scale orderings disagree) was never testable. E-0018 (own-versus-borrowed competitor spans) was infeasible and is now moot. I accept the reviewer's major point: E-0019 has no final `audit.json` or `verdict.json`, so every status change below depends on a zero-GPU-hour audit of the attempt that already ran, and I flag this to the PI. On the minor point I chose a third option. C-0072 is **parked**, not graveyarded (my draft) and not left open (the reviewer). For the same reason, C-0057 to C-0063 stay parked and are not killed. I am confident in the numbers. The reviewer separately recomputed the bootstrap intervals and the target-budget means from the saved hidden states, and they match the archive. That checks the arithmetic. It does not add independent evidence.

## Answers to the review

**I1 (major): E-0019 has no final audit or engine verdict.** Accept. The reviewer proposes auditing the archived successful attempt against the frozen document hashes, the arm identities, the sanity checks and the paired contrasts. It would also reconcile the crashed smoke job with the successful full jobs and record the engine decision without rerunning inference. That is the cheapest way to settle the gap (0 GPU-hours), and I adopt it as written. I checked it critically: does the missing audit change the decision? Probably not. Two models reproduced the numbers, J (the prose divergence score) matches the archive within 0.86% for all 12 recomputed arms, and the job ledger shows the crash was in smoke run 2 and not in the full runs. Still, the ledger rule makes `refuted`/`supported` depend on an audited experiment, so the formal status cannot be skipped. **What changes:** every status note now says it depends on the audit. The vote sets `escalate: true` so the PI or engine runs the audit. If the audit fails, T10 reopens at A and no statuses change.

**I2 (minor): C-0072 should stay open, not be graveyarded.** Alternative. The reviewer is right that graveyarding C-0072 records it as falsified when it was never tested. No budget had a resolved negative projected contrast, which is the premise its test needs. Leaving it `open` in a thread that is closing would orphan it, though: no thread owns it, so nothing would ever test it. `parked` is the accurate status. It means untested, waiting for a premise, and it carries a revive condition: an independently registered comparison establishes a resolved negative projected contrast. The same reasoning applies to C-0057 to C-0063, which my draft had also graveyarded. They are already parked, they were never tested, and their premise (knapsack protection of the competitor directions) is now refuted, not just absent. I keep them parked with updated notes and take them out of the kill list. The only claim killed is C-0039, which the experiment refuted.

```response
- id: I1
  issue: "E-0019 reproduces the KILL row, but the bundle has no final audit.json or engine verdict.json, so formal acceptance of the attempt is unresolved."
  decision: accept
  reason: "A zero-GPU-hour audit of the archived attempt (document hashes, arm identities, sanity checks, paired contrasts, smoke-crash reconciliation) is cheap and required for refuted/supported statuses; all status changes are now stated as conditional on it and the vote escalates the audit to the PI."
- id: I2
  issue: "No budget had a resolved negative projected contrast, so C-0072 (projected and logit-scale orderings disagree) is untested and should not be graveyarded."
  decision: alternative
  reason: "Graveyarding wrongly marks an untested claim as falsified, but leaving it open in a closing thread orphans it; parking C-0072 with a revive condition (an independently registered comparison first establishes a resolved negative projected contrast) is accurate, and the same logic keeps C-0057 to C-0063 parked rather than killed."
```

## Analysis

### E-0018: own versus borrowed competitor spans (infeasible)
- **Prereg.** E-0018 compared each recipient prefix's projected error on its own five competitor directions with the error projected on directions borrowed from matched "donor" prefixes in the same document. It predicted that own-minus-donor (knapsack minus `s0le`) is negative at 5.155 and 5.762 GiB. `s0le` is the configuration picked by the search that minimizes J. The engine's record: `audit.json` says `outcome: infeasible`, `pass: false`, 0 jobs, 0 GPU-hours. [OBS:results_inbox/E-0018/audit.json]
- **What blocked it.** The only archived head-input states were from E-0011's synthetic prompts, which have one scored position per prompt order and no documents. The prose archive held only scalar summaries. That left 0 eligible documents, 0 recipients and 0 donor maps. [OBS:results_inbox/E-0018/results/input_inventory.json]
- **What it means.** There is no measurement. E-0018 tested a conditional refinement of C-0039, and E-0019 now refutes that parent, so E-0018 should be neither redesigned nor rerun. [INFER]

### E-0019: does decision-subspace error rank the knapsack correctly on prose?

**Prereg.** At each scored position, e is the error in the final hidden state (compressed minus FP16, after the final norm). V holds the 5 output-weight differences between the FP16 top-1 token and tokens 2–6. A = ‖Pe‖² is the error inside the span of V, T = ‖e‖² is the total error, and L = ‖Ve‖² is the error on the logit scale. Contrasts are knapsack minus `s0le`, paired over 16 held-out gov_report documents with 512 positions each, using a 10,000-replicate whole-document bootstrap (seed 11).
- **Win:** the upper bound of A is below 0 and the lower bound of T is above 0, at both 5.155 and 5.762 GiB.
- **Kill:** the lower bound of A is above 0 at either target, once the sanity checks pass.
- Anything else is HOLD.

There is no engine `verdict.json`. The locked analysis returned `KILL` on the held-out set (primary) and on the selection set (secondary). [OBS:results_inbox/E-0019/attempts/attempt-1/results/analysis.json]

**Raw numbers (held-out, knapsack − `s0le`, mean over 16 documents [95% bootstrap interval]).** A, T and the TR control are in squared hidden-state units per position. L is in squared logit units.

| Budget (GiB) | Historical macro diff (pts) | A projected | T total | L logit-scale | J_ref | Top-1 change rate |
|---|---|---|---|---|---|---|
| 4.548 | −1.31 | +0.896 [+0.557, +1.232] | +386.9 [+311.4, +461.1] | +5.00 [+2.44, +7.95] | +0.0186 [+0.0159, +0.0213] | +2.95 pt [+2.21, +3.67] |
| **5.155** | **+0.87** | **+0.534 [+0.273, +0.772]** | +116.8 [+70.5, +171.3] | +3.64 [+2.66, +4.64] | +0.0038 [+0.0022, +0.0055] | +0.12 pt [−0.56, +0.87] |
| 5.357 | −0.74 | +0.124 [−0.148, +0.346] | +31.4 [+3.1, +59.5] | +0.80 [−0.09, +1.66] | +0.0010 [+0.0001, +0.0020] | +0.35 pt [−0.02, +0.71] |
| **5.762** | **+1.06** | **+0.503 [+0.225, +0.848]** | +37.9 [+17.4, +61.0] | +2.12 [+1.15, +3.15] | +0.0002 [−0.0006, +0.0010] | −0.32 pt [−0.84, +0.26] |

- **Spread across documents.** The target A contrasts are +0.533 ± 0.526 and +0.503 ± 0.653 (standard deviation over the 16 paired documents). Each arm had one deterministic evaluation per document set. [OBS:E-0019]
- **Selection set.** On J's own 16 documents (secondary), A is +0.835 [+0.537, +1.140] at 5.155 GiB and +0.240 [+0.113, +0.367] at 5.762 GiB. T is +89.5 [+48.8, +134.3] and +19.3 [+0.2, +37.1]. [OBS:E-0019]
- **By-hand recomputation from the per-document differences.**
  - Held-out: 2 of 16 documents are negative at each target.
  - Leave-one-out at 5.762 GiB: removing the largest document (+2.29) leaves a mean of +0.38.
  - Selection set: 1 of 16 documents is negative at 5.155 GiB and 4 of 16 at 5.762 GiB, all near zero.
  - The kill does not rest on one document. [INFER]

**Sanity and known-answer tests (all passed).**
1. FP16 against a repeated FP16 pass gave exactly 0 for A, T and L.
2. Under isotropic noise, A/T was 0.0011925, 0.0012018 and 0.0011953 (seeds 11, 23, 47) against the expected 5/4096 = 0.0012207, with |z| ≤ 0.81. Error placed inside the span gave a ratio of 1 within 1e-14.
3. Scored positions aligned with the evaluator, with no gap-reconstruction violations.
4. The formal J check on the selection set came within 0.68% of the archive for `s0le` and 0.37% for the knapsack, inside the 2% limit. All 12 recomputed arms came within 0.86%.
5. The decision-table fixtures returned the intended outcomes.

[OBS:results_inbox/E-0019/attempts/attempt-1/results/analysis.json]

**Applying the rule as written.**
- **C-0039 is refuted.** The kill row matches at both targets on both document sets.
- **C-0071 is supported.** Its criterion on the KILL branch is that the point-estimate signs of A and T agree at all four budgets, and every contrast is positive. At 5.357 GiB the A interval crosses zero, so the ordering at that one budget is uncertain even though the four-budget sign criterion passes.
- **C-0072 is untested.** Its condition needs A resolved below 0, and that never happens.

All three depend on the audit in I1. [OBS:E-0019]

**A concern about the C-0071 rule (kept separate from applying it).** For one pair of arms, sign agreement is a weak test. Both arms put a similar small share of their error in the span, about 0.33–0.41%, roughly 3 times the isotropic 0.12%. So "supported" means only that, for this pair on this prose, the projection did not reorder the arms compared with total error. [INFER]

### Deviations and impact
1. The 9 evaluator passes ran as one job per document set. Each arm was still its own pass. No impact.
2. J was recorded both against dense FP16 and against FP16 through the cache path, and each was compared with its matching archive. No impact on A, T or L.
3. Two smoke runs crashed on probe bugs (a tensor still carrying gradients, then an undefined `nd`). The third smoke run and both full jobs succeeded. Their 0.30 GPU-hours are counted.
4. The 2-minute CPU analysis ran on the head node, against the operations rule. Recorded; no effect on results.
5. The upper bound for the permitted pool was not computed. That is correct, because it belonged to the PROMOTE branch only.

**Exec report against raw data.** The report's tables match `analysis.json`. It lists `results/raw/` as present, but `RAW_MOVED.txt` says the 1.5 GB of arrays were moved off the bundle. [OBS:results_inbox/E-0019/attempts/attempt-1/results/RAW_MOVED.txt]

### Alternative explanations for the kill
| Alternative | Strength | Reason |
|---|---|---|
| Pipeline bug or wrong arms | Weak | All 5 sanity tests passed, J reproduces within 0.86%, and FP16 against itself gives exactly 0. |
| Document-sampling noise | Weak | Both target intervals exclude 0 on two disjoint 16-document sets. |
| Wrong competitor rank | Weak | The archived rank-1 top-two-gap error (C-0065) also favoured `s0le`. |
| Prose is the wrong domain | Weak | The synthetic task-prompt test E-0011 was also adverse (C-0064). |
| 4,096 tokens is too short compared with the 16K benchmarks | Open, untested | This is a different hypothesis: C-0063, slower error growth with context. [SPEC] |

### New observations
- **C-0084: the knapsack is worse on every prose reading.** On both document sets the knapsack's A, T, L and the TR control are higher at all four budgets (TR is resolved higher at all four). The size of the T excess (+387, +117, +31, +38) does not follow the benchmark sign (−1.31, +0.87, −0.74, +1.06 macro points). [OBS:E-0019]
- **C-0085: a larger share of the knapsack's error falls on the decision subspace at the budgets where it wins.**
  - Pooled A/T, knapsack against `s0le`: 0.00363 vs 0.00355 (5.155 GiB) and 0.00409 vs 0.00357 (5.762 GiB) on the held-out set. On the selection set: 0.00364 vs 0.00331 and 0.00353 vs 0.00329.
  - The order reverses at 4.548 GiB.
  - No interval was computed, so this is descriptive only. [OBS:E-0019]
- **Top-1 change rate follows the inverse order of the benchmark differences.** This is recorded only. The metric is already closed in the graveyard (G-0001, G-0057) and no `revive_if` condition is met. With 4 budgets the chance of a perfect order match is 1 in 24, and the target intervals contain zero. [INFER]

## Open questions
- **Does E-0019 pass a formal audit?** We don't know yet. The cheapest check is the zero-GPU-hour audit described in I1.
- **Could any reading reorder the arms at 16K tokens?** We don't know yet. The cheapest check is the same probe on 4 documents at 16K, about 1–2 L40S GPU-hours. That question belongs to C-0063 or to the main thread's S2, and the charter's exclusion of J length variants must be checked first. [SPEC]

## Ranked shortlist
1. **Audit E-0019 attempt-1 (0 GPU-hours), then close T10.** C-0039 is refuted by its preregistered kill row on two document sets.
2. **Pass C-0084 and C-0085 to the main thread's S2.** They are audited-run evidence (once the audit passes) that prose fidelity readings, the decision-subspace projection included, do not explain the knapsack's wins.

## Knowledge updates

```claims-jsonl
{"op":"update","id":"C-0039","status":"refuted","evidence":[{"type":"experiment","ref":"E-0019"}],"notes":"Iteration 52 (A, gate): E-0019 met the preregistered kill row. On 16 held-out gov_report documents (4,096 tokens, J evaluator positions), knapsack-minus-s0le error projected onto each position's five answer-minus-competitor unembedding directions was +0.534 [+0.273,+0.772] at 5.155 GiB and +0.503 [+0.225,+0.848] at 5.762 GiB, with total error also higher, and J's 16 selection documents gave the same signs; all five sanity tests passed. Valid only once the zero-GPU-hour audit of E-0019 attempt-1 passes (no audit.json in the bundle); if the audit fails, the status reverts to hypothesized."}
{"op":"update","id":"C-0071","status":"supported","evidence":[{"type":"experiment","ref":"E-0019"}],"notes":"Iteration 52 (A, gate): by the E-0019 decision rule as written, the point-estimate signs of projected, total and logit-scale knapsack-minus-s0le error on Qwen3-8B 4,096-token prose were all positive at 4.548, 5.155, 5.357 and 5.762 GiB on both 16-document sets; the projected interval at 5.357 GiB crosses zero. Narrow scope: sign agreement for one arm pair is a weak test, since both arms place about 0.33 to 0.41 percent of error energy in the span. Valid only once the audit of E-0019 attempt-1 passes."}
{"op":"update","id":"C-0072","status":"parked","notes":"Iteration 52 (A, gate): untested, because E-0019 found no budget where the knapsack's projected error was resolved below s0le's, which is the premise of the test. Parked rather than killed because it was never tested. Revive when an independently registered comparison first establishes a resolved negative projected-error contrast, then score competitor-gap energy on the same frozen positions."}
{"op":"update","id":"C-0057","status":"parked","notes":"Iteration 52 (A, gate): stays parked; its premise that the knapsack protects answer-separating directions (C-0039) was refuted by E-0019 on prose at 5.155 and 5.762 GiB, pending E-0019's audit. Untested itself, so not killed."}
{"op":"update","id":"C-0058","status":"parked","notes":"Iteration 52 (A, gate): stays parked; its premise that the knapsack protects answer-separating directions (C-0039) was refuted by E-0019 on prose at 5.155 and 5.762 GiB, pending E-0019's audit. Untested itself, so not killed."}
{"op":"update","id":"C-0059","status":"parked","notes":"Iteration 52 (A, gate): stays parked; its premise that the knapsack protects answer-separating directions (C-0039) was refuted by E-0019 on prose at 5.155 and 5.762 GiB, pending E-0019's audit. Untested itself, so not killed."}
{"op":"update","id":"C-0060","status":"parked","notes":"Iteration 52 (A, gate): stays parked; its premise that the knapsack protects answer-separating directions (C-0039) was refuted by E-0019 on prose at 5.155 and 5.762 GiB, pending E-0019's audit. Untested itself, so not killed."}
{"op":"update","id":"C-0061","status":"parked","notes":"Iteration 52 (A, gate): stays parked; E-0019 showed the knapsack-minus-s0le projected error resolved positive on two disjoint 16-document sets, so document sampling does not obscure the ordering at 4,096 tokens. Untested as stated, so not killed."}
{"op":"update","id":"C-0062","status":"parked","notes":"Iteration 52 (A, gate): stays parked; its premise (C-0039) was refuted by E-0019, and leave-one-document-out at 5.762 GiB keeps the projected contrast positive (+0.38). Untested as stated, so not killed."}
{"op":"update","id":"C-0063","status":"parked","notes":"Iteration 52 (A, gate): stays parked; E-0019 measured only 4,096-token prose, so slower knapsack error growth with context is untested. It may be revived independently of C-0039 by a stated length-dependent error-growth theory predicting a knapsack-favouring reversal at 16K tokens, after checking the charter's exclusion of J length variants."}
{"op":"add","id":"C-0084","kind":"observation","title":"Knapsack worse on every prose error reading","statement":"On Qwen3-8B 4,096-token gov_report prose (16 held-out and 16 selection documents), the knapsack configuration has higher final-hidden-state error than s0le in total energy, competitor-subspace energy, logit-scale competitor energy and the TR control reading at every budget from 4.548 to 5.762 GiB, and the size of the total-energy excess (+387, +117, +31, +38 at 4.548, 5.155, 5.357, 5.762 GiB) does not follow the sign of the historical benchmark macro difference (-1.31, +0.87, -0.74, +1.06 points).","status":"observed","evidence":[{"type":"experiment","ref":"E-0019"}],"parents":["C-0039"],"predictions":["Any 4,096-token prose hidden-state error reading ranks s0le above the knapsack at 5.155 and 5.762 GiB."],"falsified_by":"A replication on fresh gov_report documents at 4,096 tokens gives a knapsack-minus-s0le total-energy interval wholly below zero at 5.155 or 5.762 GiB.","source":"A"}
{"op":"add","id":"C-0085","kind":"observation","title":"Knapsack concentrates more error on competitor directions","statement":"On Qwen3-8B 4,096-token gov_report prose, the pooled ratio of competitor-subspace error energy to total error energy is higher for the knapsack than for s0le at 5.155 GiB (0.00363 vs 0.00355 held-out, 0.00364 vs 0.00331 selection) and 5.762 GiB (0.00409 vs 0.00357, 0.00353 vs 0.00329) and lower at 4.548 GiB, so at the budgets where the knapsack wins on benchmarks it puts relatively more, not less, of its error on answer-separating directions; no interval was computed for the ratio.","status":"observed","evidence":[{"type":"experiment","ref":"E-0019"}],"parents":["C-0039"],"predictions":["A paired document-bootstrap interval on the knapsack-minus-s0le ratio difference at 5.762 GiB lies wholly above zero."],"falsified_by":"A paired document-bootstrap 95 percent interval of the ratio difference at 5.155 or 5.762 GiB lies wholly below zero.","source":"A"}
```

```graveyard-jsonl
{"claim_ids":["C-0039"],"summary":"Benchmark-free search metric that scores a compressed Qwen3-8B configuration by its final-hidden-state error energy projected onto each position's answer-minus-competitor unembedding directions, predicting that the knapsack wins at 5.155 and 5.762 GiB because its larger total error avoids those directions.","reason":"In E-0019 on 16 held-out 4,096-token gov_report documents, the knapsack-minus-s0le projected error was resolved above zero at 5.155 GiB (+0.534, interval +0.273 to +0.772) and 5.762 GiB (+0.503, +0.225 to +0.848), meeting the preregistered kill row, with the same signs on J's 16 selection documents; the earlier synthetic-prompt test E-0011 was also adverse, so the metric ranks the knapsack wrongly on both prose and task prompts (pending the formal audit of E-0019).","revive_if":"A measurement at the benchmark context length (16K tokens) or at scored benchmark decision positions on non-verdict items shows the knapsack's projected error resolved below s0le's at both 5.155 and 5.762 GiB while its total error is resolved higher."}
```

No literature searches were run in this stage, so there are no `refs-jsonl`, `searches-jsonl` or `matrix-csv` blocks. This thread has nothing queued or pending, so there is nothing to cancel.

```threads
threads:
  - problem: C-0011
    key_hypothesis: C-0038
    key_solution: null
    why: "With the decision-subspace metric refuted, the deciding question is whether any knapsack-independent configuration that spends the budget beats the knapsack at all, which the uniform-sample test of C-0038 answers."
```

~~~brief
**What changed.** The idea that the knapsack wins because its compression error avoids the directions that decide the next token is refuted on prose, pending a formal audit of the run.
**Question.** On 4,096-token report documents, is the knapsack's hidden-state error smaller than that of `s0le` (the pick of the search that minimizes prose divergence from the 16-bit model) along each position's answer-versus-competitor directions, at 5.155 and 5.762 gibibytes (GiB)?
**Result.** No, it is larger: +0.53 (95% interval +0.27 to +0.77) at 5.155 GiB and +0.50 (+0.23 to +0.85) at 5.762 GiB, on 16 held-out documents. A second set of 16 documents agrees. The knapsack's total error and logit-scale error are also higher at every budget, even where it wins on benchmarks. The follow-up E-0018 had no archived data and is moot.
**Why we think so.** All five preregistered sanity checks of the experiment passed, and both models independently reproduced the numbers. The formal audit record is missing, so the status changes wait on a zero-GPU-hour audit.
**What would prove it wrong.** The same measurement at the 16K benchmark length, or at real answer positions, showing the knapsack's projected error lower at both budgets.
**Disagreements.** None on the verdicts. One model wanted to graveyard the conditional follow-up claim about projected versus logit-scale orderings, and the other wanted it kept open. It is now parked as untested, and the related follow-ups stay parked rather than killed.
**Next.** Audit the finished run (0 GPU-hours), then close this thread.
~~~

~~~research-md
# Decision-subspace error as a search metric (thread T10) — research overview
## Problem
We want a benchmark-free metric that picks weight precision, key/value cache precision and ThinK pruning for Qwen3-8B at 16K context, and that beats both a knapsack search and a grid at equal memory. The knapsack beats `s0le` (the pick of a search that minimizes the prose divergence score J from the 16-bit model) by 0.87 eight-family macro points at 5.155 gibibytes (GiB) and by 1.06 at 5.762 GiB. It loses by 1.31 at 4.548 GiB and by 0.74 at 5.357 GiB. Every prose fidelity reading tried before this thread ranked the knapsack worse at its two winning budgets. This thread tested one theory-derived way out, C-0039: the knapsack's larger total error might avoid the hidden-state directions that separate each position's top answer from its competitors (differences of output-layer weight rows), so a metric counting only the error in that subspace would rank the knapsack correctly.
## What is established
- **C-0039 is refuted, pending a formal audit.** E-0019 captured final hidden states at J's 512 scored positions on 4,096-token gov_report documents. The knapsack's subspace error was higher than `s0le`'s, not lower: +0.53 (95% interval +0.27 to +0.77) at 5.155 GiB and +0.50 (+0.23 to +0.85) at 5.762 GiB on 16 held-out documents. J's own 16 documents agreed. All five sanity checks passed, J was reproduced within 0.9% of the archive, and both models reproduced the numbers. The run still lacks its formal audit record.
- **C-0071 (subspace error tracks total error) holds for this pair, pending the same audit.** Subspace, total and logit-scale error had the same sign at every budget. This is a weak test, because both configurations put a similar small share of their error in the subspace.
- **Observation C-0084.** The knapsack has more prose error on every reading at every budget, and the size of its excess does not follow the benchmark sign.
- **Observation C-0085 (descriptive only, no interval).** At its winning budgets the knapsack puts a slightly larger share of its error on the competitor directions, which is the opposite of protection.
- **Earlier synthetic test E-0011 (C-0064, audited experiment).** On synthetic task prompts the predicted pattern also failed.
## Current hypotheses
None remain active in this thread. The key open hypothesis for the project, C-0038 (a uniform sample of feasible configurations can beat the knapsack), belongs to another thread.
## Tried and dropped
- C-0039 (decision-subspace error metric): refuted by E-0019 on two document sets.
- C-0072 (subspace and logit-scale orderings disagree): parked as untested, because no budget showed the lower subspace error its test needs.
- C-0057 to C-0063 (explanations of where the protection comes from): stay parked, because their premise was refuted. C-0063 (knapsack error grows more slowly with context) may return on its own if a length theory predicts a reversal at 16K tokens.
- E-0018 (own versus borrowed competitor directions): infeasible because no prose states had been archived, and now moot.
- Prose top-1 flip rate happened to order the four budgets like the benchmarks did. It was closed earlier (graveyard G-0001 and G-0057) and is not re-proposed.
## Open questions and next step
First, audit the finished E-0019 run against its frozen documents, configurations and analysis (0 GPU-hours). If the audit fails, this thread reopens. Second, could the ordering change at the 16K benchmark length? We don't know yet. The cheapest check is the same probe on four documents at 16K, about 1–2 GPU-hours, but it belongs to the main thread's problem search, after checking the charter's exclusion of J length variants. Then close this thread.
~~~

## Vote

E-0019 meets its preregistered kill row at both target budgets on two disjoint document sets, and both models reproduced the numbers. More compute cannot reverse a sign that is already resolved, so there is no HOLD case. E-0018 has no data and no remaining question. The children of C-0039 stay parked because they are untested, and the 16K-length question belongs to the main thread. The one missing step is the formal audit of E-0019. It costs 0 GPU-hours, but the refuted and supported statuses need it, so I escalate it without blocking. If the audit fails, this thread should reopen at A.

```vote
next: STOP
focus: [C-0039, C-0071]
reason: "E-0019 refutes C-0039 (knapsack error avoids answer-separating directions) at both target budgets on two 16-document prose sets, E-0018 had no data, and the follow-ups stay parked; close this thread once the zero-GPU-hour audit of E-0019 confirms the run."
est_cost_gpu_h: 0
unresolved_fatal: []
kill: [C-0039]
park: [C-0072]
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: low
escalate: true
escalate_reason: "E-0019 (the prose test that refutes the decision-subspace metric C-0039) has no final audit.json or verdict.json; please run a zero-GPU-hour audit of its finished attempt-1 against the frozen document hashes, configurations and locked analysis so the refuted/supported statuses can apply; if it fails, reopen thread T10."
```