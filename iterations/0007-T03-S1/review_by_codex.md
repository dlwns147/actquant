**Prefer B for testing C-0031**, the claim that resampling repeated questions together would make the archived 95% confidence interval include zero at 5.155 GiB. B preserves the original score and changes which observations are drawn together, so an endpoint change can be attributed to the resampling decision. A identifies a valuable earlier implementation, but its numerical thresholds cannot establish which source of dependence matters. Neither candidate has measured the corrected interval. [INFER]

## Candidate A

**Fatal flaws.** Two errors invalidate A’s proposed interpretation of an otherwise worthwhile replay. [INFER]

- The ratio of 200 rows to 175 unique prompts does not give an upper bound of 1.14 on variance inflation. For a simple counterexample, suppose 150 independent questions occur once and 25 occur twice, with identical paired scores within each question and equal variance across questions. Relative to 200 independent rows, the variance multiplier is then \((150+25\times 2^2)/200=1.25\). Even this simple arrangement exceeds A’s claimed maximum. Likewise, the proposed macro variance multiplier of 1.36 is a useful approximation for a symmetric interval that scales around a fixed estimate. A percentile bootstrap’s lower endpoint can move without that proportional change in width. Neither threshold can decide the ledger outcome. [INFER]
- A treats prompt, query, and source-document clusters as nested and interprets a crossing under document clustering alone as falsifying C-0031. A query may occur with different documents, and a document may support several queries. Even genuinely nested clusters need not give successively wider paired intervals. More importantly, the registered falsifier requires **positive query-clustered lower bounds at both 5.155 and 5.762 GiB**. A document-level crossing cannot supply the missing second query-level result. [OBS:knowledge/claims.jsonl] [INFER]

**Evidence problems.** The project charter records a gold-answer log-probability of −6.06 on an L40S remeasurement versus −6.10 in storage. That comparison does not establish run-to-run variability on the A100 used for the verdict, a change in generated answers, or a change in the difference between configurations. A’s proposed 2% output-change and 0.4 macro-point thresholds have no demonstrated connection to that observation. One additional run could reveal a discrepancy, but agreement in that run could not rule out run noise. [OBS:CHARTER.md] [INFER]

**Fixable weaknesses.** A should name one primary interval construction matching the archive and quantify its simulation error. Its synthetic duplication check should apply the predicted \(1/\sqrt{2}\) shrinkage to the duplicated task’s row-based interval. Duplicating one task need not shrink the entire eight-family interval by that factor. Likewise, removing a family changes the score being estimated, so a sign change after removal cannot identify the source of variance inflation. A also covers four budgets without accounting for the remaining archived budgets requested for per-task reporting. [OBS:process/directives.md] [INFER]

**Unique value.** Retain A’s identification of the December 1 reader `icctl_read2.py`. The project log records that it checked duplicate-score consistency and jointly resampled shared hashes across configuration contrasts. That is a concrete implementation to inspect when reconstructing the historical analysis. Its use on classification controls does not establish the interval for the intact configurations across all eight families. [OBS:context/PROJECT_recent.md] [INFER]

**Clarity.** A calls S7 “audit,” although the project process assigns execution and audit to S7 and requires a locked preregistration for entry. It also introduces “BCa” without explaining that this is a bias-corrected and accelerated bootstrap interval, and “delta80” without explaining that it is an effect size detectable with 80% power. These distinctions matter because the historical interval and the prospective power calculation answer different questions. [OBS:process/PROCESS.md] [OBS:knowledge/claims.jsonl] [INFER]

## Candidate B

**Fatal flaws.** None identified in the primary comparison. B correctly distinguishes failure of the lower-budget prediction from satisfaction of the registered two-budget falsifier. [OBS:knowledge/claims.jsonl] [INFER]

**Evidence problems.** The cited paper exists under the exact title [*Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations*](https://arxiv.org/abs/2411.00640), arXiv:2411.00640. It supports B’s general rationale for estimating uncertainty in differences between model scores over sampled questions. Whether the archived paired differences agree within repeated questions remains an empirical question, which B leaves open. [FACT:arXiv:2411.00640] [INFER]

**Fixable weaknesses.** B says to resample within the original strata and synchronize questions shared across tasks. The preregistration needs to say exactly how a question appearing only in coarse classification, only in fine classification, or in both receives its draw count. Add a synthetic example containing all three cases and check the two task scores and their covariance against a hand calculation. B’s current synthetic tests verify within-query duplication, but an implementation could pass both while independently drawing the same question in the two tasks. The earlier power audit explicitly identified this failure mode. [OBS:process/directives.md] [INFER]

**Unique value.** B separates the exact evaluation instance used to pair the configurations from the broader question identity used for resampling. It keeps every original row and weight, checks the archived endpoints first, and leaves the result inconclusive if identities or endpoint signs cannot be resolved. Its distinction between missing logits and mismatched outputs also preserves valid scored pairs while guarding against comparing different questions. [INFER]

**Clarity.** Replace “advance the proposal to S7 for preregistration” with “lock the preregistration before entering S7 for execution and audit.” Define “grid” as the grid-search baseline when explaining why this historical two-configuration replay cannot settle the prospective comparison. [OBS:process/PROCESS.md] [INFER]

## Head-to-head judgment

Advance B’s CPU-only replay, using A’s December 1 reader as the implementation reference. Before execution, require a known-answer check for questions shared across tasks. The deciding measurement is the query-clustered lower endpoint at each target budget, with the original paired point estimate preserved. [INFER]

```verdict
preferred: B
fatal:
  A:
    - "The duplicate-count bound and variance threshold cannot determine whether the bootstrap lower endpoint crosses zero."
    - "The query-versus-document decision rule can misattribute dependence and falsify the claim without meeting its two-budget criterion."
  B: []
fabrication_suspected:
  A: []
  B: []
```