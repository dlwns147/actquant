I've read the charter, the ledger entries for C-0008, C-0020 and C-0024 to C-0026, and the R17 record. Here is the review.

# Phase B review: T02 (C-0025, within-pair ordering on TREC coarse)

## Summary
Both candidates propose the same core measurement. It is a teacher-forced scoring of every terminated class label on the 175 unique archived TREC coarse prompts under the four R17 label maps, followed by a knapsack-minus-FP16 pairwise log-odds AUROC (area under the ROC curve) contrast. That is the right instrument, and neither candidate has a fatal flaw. Candidate A is the more complete design:
- It budgets a re-score noise floor.
- It adds κ_q (the share of each question's log-odds change not explained by a constant per-pair offset), which separates C-0024 from C-0026.
- It adds s0le, the J-search pick that matches FP16's 0.680 accuracy, as a control.
- It explicitly shares the run with T01.

Candidate B adds two ideas that are worth keeping:
- A frozen precedence rule for when the positive-lower-bound test and the ±0.02 equivalence margin overlap. The PI flagged this overlap as unresolved.
- A split of the AUROC change into comparisons corrected and spoiled, which exposes cancellation.

I am fairly confident in this ranking.

## Candidate A

**Fatal flaws.** None. The design matches the measurement and the margins already registered on C-0020 (the open question of whether the gain includes better ordering): ε_O = 0.02, ε_acc = 0.02, ε_κ = 0.10, fixtures F1 to F3 and the 95 % greedy-agreement gate. A says so and adds no new margins.

**Evidence problems.**
- The numbers check out against the ledger. C-0008 records 0.789 for the knapsack at both budgets against 0.680 for FP16. A converts that gap to "about 19 of 175 prompts", and 0.109 × 175 ≈ 19. The R17 cost figure ("~1.5 L40S-h per arm, 727 prompts × 4 maps") matches PROJECT_recent.
- A cites no papers, so there is no fabrication risk.
- A minor gap: C-0008's accuracies were measured on L40S. A should state that every arm, including FP16, runs on L40S so the contrast stays on one hardware type.

**Fixable weaknesses.**
1. *The overlap is not resolved.* A's C-0025 row reads "lower bound > 0, outside the margin". It does not say what is recorded when the 95 % lower bound is above 0 but the 90 % interval still lies inside ±0.02. The ledger's prediction and falsifier for C-0025 conflict in that case. B's precedence rule should be adopted.
2. *κ_q is ill-defined under a pure offset.* Under a pure offset the total change variance around the pair offset is about zero, so the ratio becomes 0/0. A needs a denominator floor, or should define κ_q relative to the variance of the FP16 log-odds.
3. *The noise floor may be trivially zero.* A deterministic FP16 re-run on the same GPU may give a floor of exactly zero. A should state whether nondeterminism is expected. If not, the floor should come from a perturbation such as cross-GPU runs or batch order.
4. *Vague and inconsistent rows.* The C-0026 row in the prediction table says "partly closed", which is not a testable prediction. Pairs are "weighted by count", while B uses equal pair weights. One weighting must be frozen.
5. *Proposal 2 cannot overturn anything.* C-0008's notes say non-replication on the train-split set ("P-main") "does not bear on" C-0008, so Proposal 2 can only add generality. A acknowledges this, and gating Proposals 2 and 3 on Proposal 1 is correct.

**Unique value.**
- Step 0 checks whether the stored R17 outputs already hold the scores, which would make the run cost nothing.
- The FP16 run is repeated to give a noise floor.
- s0le acts as an instrument control: a large AUROC change for s0le would flag the instrument as suspect.
- Proposal 1 is shared with T01, which avoids running the same measurement twice.
- Proposal 3 resamples the 16K demonstration set to separate a property of the model from an interaction with one demonstration context.
- A explains why a supported C-0025 would show that fidelity-to-FP16 metrics cannot reward this gain.

**Clarity.** Good. Small fixes: define "terminated log-likelihood" at first use, and say what "P-main" is before using the name.

## Candidate B

**Fatal flaws.** None.

**Evidence problems.**
- The citation arXiv:2102.09690 ("Calibrate Before Use: Improving Few-Shot Performance of Language Models", Zhao et al.) is real, correctly attributed and already in the project's refs. Its use is appropriate: it shows that prompt-induced label bias is a credible alternative.
- Many statements that are really design choices carry an [INFER] tag. That is harmless.
- B registers the cost as a speculative "up to 12 A100-80GB GPU-hours". The charter puts probes on L40S, and C-0008's baseline accuracies are L40S numbers. Running the contrast on A100 would break hardware comparability with C-0008 and R17 unless FP16 is also rerun there. B does run all arms on common hardware, so this is fixable, but it is the wrong default.

**Fixable weaknesses.**
1. *The noise floor is referenced but never measured.* The C-0024 row cites "measured re-score noise", yet FP16 is scored only once. This is internally inconsistent.
2. *Weak separation of C-0024 from C-0026.* Its rows for C-0024 (constant offset) and C-0026 (order-preserving, question-dependent shifts) predict the same observable: no corrected or spoiled comparisons. B admits this and passes the problem to T01. It does separate C-0025 from both alternatives, which is what T02 owns, so this is acceptable for the thread. Still, a κ-type statistic costs nothing extra once the scores exist.
3. *No control arm and no generality check.* There is no s0le control, no check of demonstration-context dependence, and no replication on items outside the verdict set.

**Unique value.**
- *Precedence rule for the overlap.* The rule is frozen before any score is read. Equivalence (the 90 % interval inside ±0.02) means "practical equivalence" even when the lower bound is above 0, and both intervals are always reported. This directly settles the C-0025/C-0026 decision-overlap point the PI recorded.
- *Corrected and spoiled fractions.* Reporting both, not only the net AUROC change, exposes cancellation.
- *Resampling scheme.* B resamples unique questions within gold class and carries every arm, budget and map with each sampled question. It also explains why resampling question pairs would overstate independence.
- *Arithmetic fixture.* The fixture is checkable by hand. Class a has scores {3, 1} and class b has {2, 0}, giving AUROC 3/4; swapping the middle scores gives AUROC 1. I verified both values.
- *Per-arm, per-map agreement gate.* A failed gate still permits a conclusion about the scored labels.

**Clarity.** Readable. It never states the 0.789 vs 0.680 numbers that motivate the test, and it should say which proposals it dropped and why, since it offers only one.

## Head-to-head
Both candidates converge on the same Proposal 1. A is more useful for the next step:
- it measures a noise floor;
- it separates all three hypotheses (C-0024, C-0025, C-0026) in one run;
- it includes the s0le control;
- it is shared with T01;
- it adds two cheap follow-ups that only run if Proposal 1 is positive.

The synthesis should adopt A's design with four changes taken from B: the frozen overlap-precedence rule, the corrected/spoiled decomposition, resampling within gold class, and the numeric fixture. It should also keep all arms on L40S.

```verdict
preferred: A
fatal:
  A: []
  B: []
fabrication_suspected:
  A: []
  B: []
```