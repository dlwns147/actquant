E-0019 (the held-out prose projection test) meets the preregistered **KILL** rule at both target budgets. I reproduced the result from the saved hidden states. The knapsack allocation had *more* error than `s0le`, the comparison allocation, along the directions that distinguish the reference model’s most likely next token from its five closest competitors. [OBS:E-0019] E-0018 (the matched-donor test) had zero eligible prose documents and contributes no measurement. [OBS:E-0018] Neither experiment has a `verdict.json`, and E-0019 also lacks a final `audit.json`, so KILL is my independently reproduced decision-table result. Formal acceptance of the attempt remains outstanding. [OBS:results_inbox]

### C-0039 — Does the knapsack preserve competitor directions despite larger total error?

**Verdict: refuted on the registered fixed-pair prose test.** E-0019 compared each compressed Qwen3-8B allocation with the same 16-bit reference. The first decision row makes any failed sanity check inconclusive. After those checks pass, a positive lower bound for projected error at **either** target refutes the claim. Promotion requires a negative upper bound for projected error and a positive lower bound for total error at **both** targets. Remaining outcomes are HOLD. [OBS:results_inbox/E-0019/prereg.md]

The table shows knapsack minus `s0le` on 16 held-out `gov_report` documents, with 512 scored positions per document. Entries are paired means and 95% document-bootstrap intervals. Projected and total energies are in squared hidden-state units per position. Competitor-gap energy measures changes in the five next-token score differences, in squared logit units per position. I recomputed all intervals from the document contrasts and independently reconstructed all three target-budget means from the hidden states and output weights. [OBS:E-0019]

| Budget (GiB) | Projected energy | Total energy | Competitor-gap energy |
|---|---:|---:|---:|
| 4.548 | +0.896 [0.557, 1.232] | +386.90 [311.39, 461.10] | +5.00 [2.44, 7.95] |
| **5.155** | **+0.533 [0.273, 0.772]** | +116.78 [70.45, 171.30] | +3.64 [2.66, 4.64] |
| 5.357 | +0.123 [−0.148, 0.346] | +31.36 [3.07, 59.50] | +0.80 [−0.09, 1.66] |
| **5.762** | **+0.503 [0.225, 0.848]** | +37.87 [17.40, 60.97] | +2.12 [1.15, 3.15] |

There was one fixed evaluation per allocation and document set. The target projected contrasts were +0.533 ± 0.526 and +0.503 ± 0.653 squared hidden-state units, respectively, where the spread is the standard deviation across 16 paired documents. Bootstrap seed 11 generated 10,000 joint whole-document resamples. The secondary 16 selection documents also triggered KILL, with projected contrasts of +0.835 [0.537, 1.140] and +0.240 [0.113, 0.367]. [OBS:E-0019]

All five known-answer checks passed in the archived analysis. The repeated held-out reference states were identical. For synthetic seeds 11, 23 and 47, the mean projected fractions were 0.0011925, 0.0012018 and 0.0011953, each within one Monte Carlo standard error of the expected 5/4096. In-span errors gave a fraction of one to numerical precision. Scored positions aligned and reconstructed gaps passed tolerance. The selection-set divergence score, J, reproduced its matching archive within 0.68% for `s0le` and 0.37% for knapsack, inside the 2% limit. Decision-table fixtures returned the expected outcomes. [OBS:E-0019]

The earlier E-0018 test asked whether the knapsack’s projected-error advantage became smaller when competitors were borrowed from another prefix in the same document. It required an established parent reversal, at least three common eligible documents, and simultaneous intervals wholly below zero at both budgets to establish an own-prefix advantage. The source archive contained one scored position per synthetic prompt order, while the prose archive contained scalar summaries. There were zero eligible documents, recipients or donor maps. Both metric arrays are empty. No seed estimates, intervals or completed sanity tests exist. The audit records `infeasible`, with zero jobs and zero GPU-hours. The unavailable-parent row preserves the prior claim status from this experiment alone. [OBS:E-0018]

### C-0071 — Does projected error rank the two allocations the same way as total error?

**Verdict: supported for these two allocations at the four registered budgets.** On E-0019’s KILL branch, the registered criterion is agreement of the **point-estimate signs** at all four budgets. Every projected and total contrast in the table is positive. The projected interval at 5.357 GiB crosses zero, so the four-budget sign criterion passes while the population ordering at that individual budget remains uncertain. [OBS:E-0019]

The evidence concerns allocation ranking on prose. At the two targets, the difference in how often compression changed the highest-scoring token was +0.12 percentage points [−0.56, +0.87] and −0.32 percentage points [−0.84, +0.26]. Thus the resolved energy differences coexist with unresolved differences in token-change frequency. These measurements do not explain the knapsack’s historical benchmark advantage. [OBS:E-0019] [INFER]

### C-0072 — Can projected energy favor knapsack while competitor-gap energy does not?

**Verdict: open.** The registered comparison applies at a budget where projected energy has an interval wholly below zero. None of the four budgets qualifies. Positive competitor-gap estimates therefore neither support nor refute the conditional claim. A follow-up becomes informative if an independently registered comparison first establishes a negative projected contrast. On that same comparison, score the frozen positions in squared logit units and test the predicted non-negative contrast. [OBS:E-0019] [INFER]

### Audit and disposition

The E-0019 executor’s numerical conclusions agree with the archived arrays. The crash feedback identifies an undefined variable in a status message. The job ledger places that crash in the second smoke job and records a successful third smoke job and both successful full jobs. The root partial report predates completion. Execution grouped the nine evaluator passes into one job per document set, compared each J value with the archive using its corresponding reference definition, and ran the CPU analysis on the head node. I found no change to the primary paired-energy calculation from those deviations. [OBS:E-0019] [INFER]

The cheapest decisive action is to audit the completed attempt against the frozen document hashes, arm identities and locked analysis, then record the formal decision. The existing intervals already settle the fixed-pair screen under its rule. A larger document run would address a different uncertainty. The donor test should stay parked unless an audited parent comparison establishes the required reversal at both targets. The thread has no queued experiment to cancel. [OBS:E-0019] [OBS:PROMPT.md] [INFER]

```verdict
pass: false
claims:
  C-0039: refuted
  C-0071: supported
  C-0072: open
issues:
  - issue: "The completed prose-test attempt reproduces the KILL row, but E-0019 has no final audit or engine verdict. The numerical claim judgments are ready for review, while formal acceptance of the attempt remains unresolved."
    counter_proposal: "Audit the archived successful attempt against the frozen document hashes, allocation identities, sanity checks and paired contrasts, reconcile the failed smoke job with the successful full jobs, and record the engine decision without repeating inference."
    severity: major
  - issue: "No tested budget had a resolved negative projected-energy contrast, so the conditional disagreement between projected and logit-scale rankings was untested."
    counter_proposal: "Keep C-0072 open until an independently registered comparison establishes the required negative projected contrast, then evaluate competitor-gap energy on the same frozen positions."
    severity: minor
```