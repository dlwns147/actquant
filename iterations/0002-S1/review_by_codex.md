## Candidate A

**Fatal flaws.** [INFER] None identified. Each proposal permits an inconclusive result. In particular, the TREC test has a valid implication at fixed label mapping. Adding a class-specific constant shifts every question’s pairwise log odds by the same amount, preserving their ordering. A also correctly requires more than unchanged average ordering to establish compatibility with a pure offset. [OBS:candidates/A.md]

**Evidence problems.** [OBS:context/codex_rounds/R17_review_by_codex.md] R17 called for terminated scores of the old and mapped names on selected prompts. That record does not establish that six terminated scores exist for every question. [INFER] A’s zero-GPU estimate covers the archive check. Whether it buys an answer to C-0020 remains unknown, which matters when ranking it above RAG adjudication. The reported identity-map TREC accuracies and the 22–15 RAG discordance are supported. [OBS:knowledge/claims.jsonl] [OBS:context/PROJECT_recent.md]

**Fixable weaknesses.**

- [INFER] Preregister the gain scenarios, simultaneous target bounds, and multiplicity rule for the 16 remaining comparisons before running the power simulation. “Reaches 80% over an identifiable range” is too permissive for an adequacy decision unless the range of scientific interest is specified. Resample shared TREC queries together across coarse and fine tasks, since independent within-task draws discard that covariance. [OBS:candidates/A.md] [OBS:context/codex_rounds/R17_review_by_codex.md]
- [INFER] For TREC, report the number of distinct questions per class and the precision of the paired ordering change. Many question pairs reuse the same few questions. Also report agreement between the highest-scoring terminated label and the greedy generation before attributing a generated accuracy gain to the score ordering. [OBS:candidates/A.md]

**Unique value.** [INFER] Preserve A’s explicit treatment of missing historical overlap, its separate outcome for question-dependent TREC changes with unresolved discrimination, and its RAG sign-reversal check. Joining first-gold log probability to the *adjudicated output type* gives the RAG diagnosis a precise interpretation even when alternative-answer probabilities are unavailable. [OBS:candidates/A.md]

## Candidate B

**Fatal flaws.**

- [INFER] **The TREC decision rule cannot identify the claimed above-FP16 mechanism.** Its primary ratio compares knapsack with `s0le` on training-split questions. The historical anomaly compares knapsack with FP16 on verdict questions. Equal aggregate FP16 and `s0le` accuracy allows different question orderings. Even on identical questions, fitted offsets can erase an accuracy gap while question-dependent score changes persist. A small raw gap also makes the ratio unstable. Neither a large ratio nor a null replication warrants B’s proposed update to C-0008. [OBS:candidates/B.md] [OBS:knowledge/claims.jsonl]
- [FACT:doi:10.1023/A:1010920819831] Standard Hand–Till AUC ranks a class’s score across examples from two classes. [INFER] With normalized multiclass probabilities, shifting a third class’s logit changes the denominator by a question-dependent amount and can reverse that ranking. B’s invariance proof applies to its **pairwise log odds**. Passing normalized class probabilities to a standard Hand–Till implementation could therefore produce apparent discrimination under a pure offset, invalidating its corroboration. [A Simple Generalisation of the Area Under the ROC Curve for Multiple Class Classification Problems](https://doi.org/10.1023/A:1010920819831)
- [INFER] **The power audit cannot trigger the proposed blocking decision.** Fewer than 100 fresh items can still yield an estimable power curve. A family total can also conceal a required task with zero coverage. B’s cutoffs leave intermediate outcomes unclassified, and its common gain against both baselines implicitly assumes equal baseline means at that budget. A larger minimum detectable effect informs planning. The charter requires PI review when a gate change is proposed. [OBS:candidates/B.md] [OBS:CHARTER.md]

**Evidence problems.** [OBS:context/PROJECT_recent.md] The −6.06 versus −6.10 hardware comparison was for `json_kv` at 4.548 GiB. It supplies no numerical tolerance for terminated TREC scores. The record also reports coarse and fine TREC discordances separately, so a coarse-only result cannot attribute their combined contribution to the HELMET deficit. [FACT:arXiv:2102.09690] [FACT:arXiv:2309.17249] The cited calibration studies support testing contextual label preferences. [INFER] They supply no evidence that changing compression allocation induces an exact question-independent offset. That remains the hypothesis under test. The cited arXiv records resolve to the listed titles. [Calibrate Before Use: Improving Few-Shot Performance of Language Models](https://arxiv.org/abs/2102.09690) · [Batch Calibration: Rethinking Calibration for In-Context Learning and Prompt Engineering](https://arxiv.org/abs/2309.17249)

**Fixable weaknesses.**

- [INFER] Replace the TREC sanity checks with deterministic fixtures. A fixed +1 nat can leave every winner unchanged, and random noise can improve an empirical ordering by chance. Choose a known threshold crossing and a known cross-class rank reversal. [OBS:candidates/B.md]
- [INFER] Keep an inconclusive branch for RAG. The original 37 discordances at 5.762 do not bound the adjudicated discordances because scorer ties are reopened. Likewise, a net gain of about 17 at 5.155 gives no paired interval without the two directional counts. A surviving advantage would establish an endpoint discrepancy for the measured cell. B’s conclusion covering “all later diagnoses” exceeds that evidence. [OBS:candidates/B.md] [OBS:context/codex_rounds/R18_review_by_codex.md]

**Unique value.** [INFER] Retain B’s explicit estimate of the probability of any false loss under a tie, its distinction between regenerable and fixed verdict items, and its coverage-first plan for collecting missing TREC scores. Its greedy-versus-constrained agreement check and RAG non-first-alias counts would strengthen A’s interpretation. Time one complete prompt per arm before adopting the GPU estimate. [OBS:candidates/B.md]

## Head-to-head judgment

[INFER] **Prefer A.** Its CPU audit yields a decision-relevant power curve, its TREC contrast directly tests the FP16 anomaly, and its RAG conclusions stay within the adjudicated task and budget. B supplies a practical fallback if the TREC archive is incomplete, but its current decision rules could change the ledger without identifying the claimed mechanism. [OBS:candidates/A.md] [OBS:candidates/B.md]

```verdict
preferred: A
fatal:
  A: []
  B:
    - "TREC ratio uses the wrong comparator and cannot identify an above-FP16 mechanism"
    - "Standard probability-based Hand–Till AUC lacks the claimed offset invariance"
    - "Power thresholds do not justify a blocking feasibility decision"
fabrication_suspected:
  A: []
  B: []
```