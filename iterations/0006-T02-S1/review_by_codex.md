**Prefer B for preregistration.** Both candidates can test C-0025, the hypothesis that compression improves the ordering of TREC coarse questions within a class pair relative to the 16-bit floating-point model (FP16). B also counts which comparisons improve and which deteriorate, so it can distinguish an unchanged average from unchanged ordering. I am confident in that design preference. Whether compression improves ordering on the archived questions remains unknown. [INFER]

## Candidate A

**Fatal flaw in the mechanism decision.** A would support C-0026, the hypothesis that question-dependent score shifts preserve ordering, when the net change in area under the receiver operating characteristic curve (AUROC) is within ±0.02 and the shifts vary across questions. Correcting one previously misordered comparison and spoiling another can satisfy both conditions while directly violating order preservation. A would also support C-0024, the constant-offset explanation, when AUROC is equivalent and fitted offsets close the accuracy gap, omitting the ledger’s additional requirement that the upper bound on question-dependent variation be at most 0.10. The same observations could therefore trigger both decisions. This invalidates A’s claim to separate all three mechanisms, although its direct ordering measurement remains usable. [OBS:knowledge/claims.jsonl] [INFER]

**Evidence problems.** A treats the intact prose-search allocation as a known-answer control because it matches FP16’s generated accuracy at 5.762 GiB. Equal accuracy constrains the number of correct predictions, while AUROC depends on the ordering of scores across questions. A large ordering difference in that comparator would be a legitimate finding. A also gives no verified literature comparison for its claimed research gap, despite documenting the nearest internal renaming experiment. Neither issue suggests a fabricated citation. [OBS:candidates/A.md] [INFER]

**Fixable weaknesses.** A’s prediction table asks for an ordering gain outside the equivalence margin, but its ledger update requires only a positive lower bound. A small, precisely positive gain could consequently be called both support and falsification. Freeze interval precedence and an inconclusive branch before scoring. Likewise, failure of the 95% agreement threshold between greedy generation and the highest-scoring complete label limits attribution to generated accuracy. It leaves a correctly computed ordering result interpretable. Finally, a demonstration-context interaction can alter the *size* of a gain while preserving its sign across all three proposed draws, so sign stability alone cannot establish a model-wide property. [OBS:candidates/A.md] [OBS:knowledge/claims.jsonl] [INFER]

**Unique value.** Retain the repeated FP16 scoring pass to measure numerical variability, and share the resulting question-level scores with the thread testing constant offsets. The proposed 500-question train-split replication addresses a separate question: whether an archived-panel gain generalizes to disjoint questions. Its replication-only status is already recorded in the claims ledger. [OBS:candidates/A.md] [OBS:knowledge/claims.jsonl]

**Clarity.** “Weighted by count” could mean weighting each class pair by its number of questions or by its number of cross-class comparisons. Those choices give different influence to common classes. The question-dependent shift ratio also needs an equation specifying the centering groups, denominator, and treatment of an exactly constant shift, for which a within-pair total variance can be zero. Both definitions affect the verdict. [INFER]

## Candidate B

**Fatal flaws.** I found none in the primary ordering test. B defines the score, gives ties half credit, and resamples whole questions while carrying their scores across models and label maps. Its numerical fixture is correct: exchanging the middle scores corrects one of four cross-class comparisons, raising AUROC from 0.75 to 1.00. This checks the direction and scale of the proposed measurement before any model result is interpreted. [OBS:candidates/B.md] [INFER]

**Evidence problems.** B represents its cited paper accurately. Zhao and colleagues found that prompts can bias few-shot models toward particular answers in GPT-2 and GPT-3. That supports the plausibility of an answer-preference explanation but supplies no evidence about compression on TREC. B maintains that distinction. [Calibrate Before Use: Improving Few-Shot Performance of Language Models](https://arxiv.org/abs/2102.09690) [FACT:arXiv:2102.09690]

**Fixable weaknesses.** B predicts changes “beyond re-score noise” but schedules only one FP16 scoring pass and gives no alternative noise estimate. Include repeated, aligned scoring wherever a mechanism decision depends on small score reversals. Once reversals exceed measured noise, they are evidence against strict order preservation on the affected comparisons, even when their net effect is zero. B’s decision to leave that explanation unresolved is too cautious in that case. Its fallback estimate also uses A100-80GB hardware, whereas the project assigns diagnostic probes to L40S and ran the original renaming probe there. Time the one-question smoke test on the designated hardware before fixing the GPU-hour estimate. [OBS:candidates/B.md] [OBS:process/directives.md] [OBS:context/PROJECT_recent.md] [INFER]

**Unique value.** Keep B’s corrected and spoiled comparison counts, equal weighting across the 15 class pairs, explicit precedence for a small but precisely positive gain, and separate checks of generated output for each model and label map. Together these choices let the reader identify whether a near-zero mean reflects stable rankings, offsetting changes, or inadequate precision, and judge whether the score result helps explain generated accuracy. [OBS:candidates/B.md] [INFER]

**Clarity.** Define “positive under renaming” before scoring: a positive mean across the three renamed maps can coexist with a negative estimate on one map. Also distinguish the proposed fixtures that operate on scores from an end-to-end check of tokenization and termination. An exact AUROC fixture can pass even when the scorer omitted a label’s final token. [INFER]

## Head-to-head judgment

Advance B’s paired ordering test, incorporating A’s repeated scoring check. It answers the thread’s question on the 175 archived questions under four fixed label maps, exposes cancellation, and preserves a valid ordering result even when agreement with generated labels is too low for attribution. Share the scores for the separate offset analysis and reserve the train-split replication for a subsequent generalization question. [OBS:knowledge/claims.jsonl] [INFER]

```verdict
preferred: B
fatal:
  A:
    - "The mechanism rules can support both constant offsets and order-preserving variable shifts even when corrected and spoiled comparisons cancel."
  B: []
fabrication_suspected:
  A: []
  B: []
```