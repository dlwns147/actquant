Candidate A is more useful for the next decision. It identifies a check that could distinguish genuine exhaustion of evaluation items from an error in the exposure inventory, and it correctly leaves the joint comparison against both baselines unresolved. [INFER] Candidate B contributes a useful test of calibration sensitivity, but its proposed six-task evaluation cannot establish either a win on the registered eight-family score or grounds for abandoning the search space. [INFER]

## Candidate A

**Fatal flaws.** I found none in the main conclusion. E-0001 (the audit of fresh evaluation items and archived baseline outputs) found no archived grid-baseline verdict on the 200-item HELMET evaluation at any of the ten memory budgets. A correctly distinguishes that missing input from evidence that the comparison has low statistical power. [OBS:experiment/audit_codex.md]

**Evidence problems.** A describes the evidence for a constant class preference as “a gain in valid labels at comparable output length.” The relevant observation is that models often produced *valid but wrong* labels of comparable length, and the knapsack baseline achieved higher coarse question-classification accuracy than the full-precision model. Label validity and correctness are different outcomes. Neither establishes that compression added a constant shift to the relative scores of two labels. [OBS:CHARTER.md] A’s benchmark citations do support its narrower point that removing tasks changes coverage. [FACT:arXiv:2410.02694] [HELMET: How to Evaluate Long-Context Language Models Effectively and Thoroughly](https://arxiv.org/abs/2410.02694) [FACT:arXiv:2308.14508] [LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding](https://arxiv.org/abs/2308.14508)

**Fixable weaknesses.**

- The proposed item-wise oracle takes the best score any of five archived configurations achieved on each item. A residual deficit would show that some losses persist even with hindsight. A closed deficit would show complementary successes, but would leave open why every *fixed* configuration lost. Define “recovers little” in macro-score points, and compute the full paired score at each target as well as recovery on baseline-winning items. [INFER]
- Recovering one fresh cluster would overturn a task’s reported zero count. With only one independent cluster, however, the registered standard error remains inestimable. The synthesis should report those two consequences separately. [OBS:process/directives.md]
- The search-coverage thread stops at a CPU analysis of archived outputs. That analysis can characterize the five existing candidates, but it leaves unexplored allocations untouched and supplies no minimal GPU proof of concept for that thread. The proposed one-item runs in the other threads check replay alignment only. [OBS:candidates/A.md] [INFER]

**Unique value.** A gives the exposure audit two concrete endpoints. A direct exposure record for every source cluster in one required task establishes a coverage obstruction. An original prompt contradicting an inferred demonstration, followed by a search ruling out other exposures, can recover a genuinely fresh item. Missing logs alone establish neither outcome. The three disputed PopQA demonstration records make that distinction immediately testable. [OBS:experiment/audit_codex.md] [INFER]

**Clarity.** “Variance-source arm” means an archived configuration whose paired score fluctuations supply the simulation’s noise. The label-preference test also needs to name its comparison explicitly: the knapsack baseline versus the full-precision model on the same questions under the same label mapping. The ledger specifies tolerances for changes in ranking, residual accuracy, and question-dependent shifts. Replacing them with “within replay noise” leaves the reader without the registered decision rule. [OBS:knowledge/claims.jsonl]

## Candidate B

**Fatal flaws.**

- The proposed archive re-score changes both the resampling unit and the task population. Cluster resampling can widen an interval while preserving the observed weighted mean. Removing tasks can move the mean even when the original interval was valid. A smaller six-task gap therefore cannot “confirm or kill” the claim that the original gap was inflated. Hold tasks and weights fixed to test clustering, then report task restriction as a separate descriptive comparison. [INFER]
- B proposes choosing the highest-scoring configuration among 32 draws per target on fresh items and using that result to judge search-space feasibility. The selected score is optimistic on those same items, and the six-task score omits required families. Even under B’s illustrative assumption that 1% of feasible configurations win, 32 independent draws at one target miss every winner with probability \(0.99^{32}\), about 72%. Such a sample can reveal a candidate worth independent confirmation. A miss on the reduced score cannot justify the proposed charter pivot. [OBS:CHARTER.md] [INFER]

**Evidence problems.** B calls fresh-item scarcity “effectively confirmed.” The PI released provisional counts after a failed audit. The audit’s twelve reported zero-count tasks include PopQA, where three candidate clusters had inferred demonstration exposure. B’s own list of eight LongBench tasks, one reranking task, and two question-classification tasks totals eleven. The distinction matters because PopQA is precisely where direct prompt evidence could change the count. [OBS:process/directives.md] [OBS:experiment/audit_codex.md]

B also treats large allocation movement for improvements below the noise level as an observation. C-0018 (whether late search incumbents moved substantially for changes smaller than measurement noise) is recorded as a parked question. The timing of late improvements alone establishes neither their noise level nor the distance between allocations. [OBS:knowledge/claims.jsonl]

The cited calibration studies are genuine and support testing sensitivity to the calibration sample. Neither establishes the size or sign of the *paired difference between these two allocations*. [FACT:arXiv:2311.09755] [On the Impact of Calibration Data in Post-training Quantization and Pruning](https://arxiv.org/abs/2311.09755) [FACT:arXiv:2405.20835] [Outliers and Calibration Sets have Diminishing Effect on Quantization of Modern LLMs](https://arxiv.org/abs/2405.20835) The long-context paper likewise supports task-dependent degradation under quantization. Its comparison does not isolate attention-key cache precision, the cause B proposes. [FACT:arXiv:2505.20276] [Does quantization affect models' performance on long-context tasks?](https://arxiv.org/abs/2505.20276)

**Fixable weaknesses.** Use the same calibration draw for both allocations within each replicate so that the contrast measures how their relative performance changes across draws. For the cache hypothesis, first establish that key precision varies sufficiently among archived allocations at fixed memory. A flat slope across five configurations with little variation cannot falsify a cache mechanism. For the synthetic copy probe, specify an output on which it predicts a different result from the previously closed copy-selectivity probe. The archive already records that detecting damage and disagreeing with the prose-fidelity score failed to identify which configuration performed better. [OBS:knowledge/graveyard.jsonl] [INFER]

**Unique value.** B distinguishes two sources of variability that A leaves largely unexplored. Changing the calibration sample while holding allocations fixed tests the stability of the compressed models. Changing the search seed while holding the objective and search budget fixed tests whether the search repeatedly chooses similar allocations. These comparisons can proceed on previously exposed diagnostic items while fresh-item provenance remains unresolved. [INFER]

**Clarity.** Define `s0le` as the archived search-selected comparator, `J` as the prose-fidelity objective, and AWQ as activation-aware weight quantization. The discrimination table should also mark outcomes as unconstrained wherever a mechanism makes no prediction. For example, failure to generate strong candidates implies nothing about the variability induced by changing the calibration sample. Calling that variability “small” makes the table appear more discriminating than the hypotheses warrant. [OBS:candidates/B.md] [INFER]

## Head-to-head judgment

Prefer A. Its exposure check can resolve a disputed exclusion without consuming fresh verdict items, and its interpretation preserves the registered comparison against grid and knapsack. Carry B’s paired calibration-draw test into the synthesis as an independent diagnostic. The joint detectable margin remains unknown. [INFER]

```verdict
preferred: A
fatal:
  A: []
  B:
    - "Changing clustering and task coverage together cannot identify inflation of the archived gap."
    - "A fresh-task best-of-sample result cannot establish the registered win or justify the proposed search-space pivot."
fabrication_suspected:
  A: []
  B: []
```