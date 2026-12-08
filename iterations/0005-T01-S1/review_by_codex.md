Candidate B is more useful for testing whether a constant class preference explains the knapsack comparator’s accuracy gain over the 16-bit floating-point reference (FP16). B estimates the shift from paired label scores and tests it on held-out questions. A’s primary fit uses only the winning labels, which can produce a residual error even when a constant shift generated the data. Neither candidate has established the mechanism experimentally. [INFER]

## Candidate A

**Fatal flaws.** A proposes fitting offsets by minimizing cross-entropy against the knapsack’s *winning labels*. Those labels discard score magnitudes. For example, if adding a fixed offset makes one label win on every training question, the hard-label objective rewards increasing that label’s offset indefinitely. The fitted offset can then predict the wrong winner on a held-out question even though the true offset is constant. A failed synthetic check would catch some instances, but passing one fixture would not validate the estimator. This invalidates the proposed use of a residual accuracy gap to reject C-0024, the constant-offset hypothesis. [INFER]

A also omits the registered requirement that greedy generation and highest-scoring terminated-label decoding agree on at least 95% of questions before attributing the generated gain to label scores. Its substitute check reproduces aggregate identity-map accuracy. Two decoders can have identical accuracy while getting different questions right, and that check does not cover the renamed maps. [OBS:knowledge/claims.jsonl] [INFER]

**Evidence problems.** The run log supports A’s identity-map baseline of 78.9% for knapsack versus 68.0% for FP16 at both budgets on the archived evaluation. It reports the matching 68.0% accuracy for the alternative compressed configuration specifically at 5.762 GiB. Even in that cell, equal accuracy does not establish a zero-offset control because gains for one class can cancel losses for another. A also acknowledges that it did not verify its contextual-calibration citation in-session. That is a citation-rule failure, with no evidence of fabrication. [OBS:context/PROJECT_recent.md] [OBS:candidates/A.md] [INFER]

**Fixable weaknesses.** A treats improved ordering as predicting a residual accuracy gain above two percentage points. Reordering questions can improve pairwise area under the receiver operating characteristic curve (AUROC) without changing any winning label. Conversely, a question-dependent shift can leave accuracy exactly reproducible by an offset. The ledger therefore needs separate decisions about score shifts, ordering, and accuracy. Failure to replicate on fresh questions would limit generalization while leaving the mechanism on the archived questions open. Comparing two GPU types also mixes hardware effects with repeat-scoring variability. [OBS:knowledge/claims.jsonl] [INFER]

**Unique value.** Retain A’s proposal to freeze offsets learned on the archive and apply them directly to fresh questions. Refitting on fresh questions would answer a weaker question about whether *some* offset works in each population. The content-free probe could also test whether a measured preference persists when the real question is removed, although correlation alone would not identify demonstrations as its cause. [INFER]

**Clarity.** “Best cross-fitted offset” needs an explicit fitting target. Predicting knapsack scores, predicting its winning labels, and maximizing accuracy against gold labels answer different questions. Also replace “full power” with a precision estimate for the fresh sample, since a larger question count alone does not guarantee a decisive equivalence interval. [OBS:candidates/A.md] [INFER]

## Candidate B

**Fatal flaws.** I found none in the primary design. Centering the six paired score differences removes a question-wide additive constant while retaining every class-pair difference. Fitting those differences on separate questions directly tests whether a fixed class preference transfers. [INFER]

**Evidence problems.** B correctly identifies the registered populations, equivalence margins, and generation-agreement requirement. The claim ledger gives a threshold of 0.10 for the question-dependent shift ratio, but the cited entry does not specify whether the ratio measures squared variation or root-mean-square variation. B labels its squared definition as a proposal. The distinction matters because a residual with 20% of the total root-mean-square magnitude has only 4% of its squared magnitude and would fall on opposite sides of the threshold. Resolve the intended scale before preregistration. [OBS:knowledge/claims.jsonl] [OBS:candidates/B.md] [INFER]

**Fixable weaknesses.** Even unchanged AUROC for *each* class pair cannot establish preserved ordering. One correctly ordered positive–negative question pair can reverse while another reverses in the opposite direction, leaving AUROC unchanged. Use the same scores to count paired rank reversals with a fixed tie rule. Also quantify the difference between the generated and constrained-decoding **accuracy gains** on discordant questions. The 95% per-arm agreement gate still allows decoder discrepancies to change the estimated gain by up to ten percentage points across two arms. B gives a sensible timing gate for missing scores, but the requested fallback GPU-hour estimate remains unspecified. [INFER]

**Unique value.** Preserve the score-based fit, the bootstrap that refits offsets after resampling underlying questions, and the explicit handling of shifts too small to distinguish from numerical noise. B also identifies a genuine decision overlap: a precisely positive AUROC change below 0.02 can satisfy both a positive-direction prediction and practical equivalence. Reporting both prevents an unwarranted decision to close the sibling discrimination thread. [OBS:knowledge/claims.jsonl] [INFER]

**Clarity.** Define the held-out residual in the squared-ratio formula as the observed knapsack-minus-FP16 pairwise shift minus the training-fold estimate. In the score-doubling fixture, call the expected positive quantity *residual score variation*. Its residual **accuracy** gap is exactly zero, which is what makes the fixture informative. [INFER]

## Head-to-head judgment

Prefer B for preregistration because its fitted quantity matches the hypothesis and its item-level generation check connects that quantity to the observed outcome. Settle the shift-ratio scale and add the paired rank-reversal count first. Retain A’s frozen-offset transfer test as a separate replication. [INFER]

```verdict
preferred: B
fatal:
  A:
    - "Fitting hard winning labels can falsely reject a genuine constant score offset."
    - "Aggregate accuracy reproduction omits the required item-level generation agreement check."
  B: []
fabrication_suspected:
  A: []
  B: []
```