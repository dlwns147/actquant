# Phase B blind review: T01 (C-0024, whether a constant class-preference offset explains the knapsack's TREC coarse gain)

**Summary.** Both candidates propose essentially the same main experiment. It uses the stored R17 renaming-probe outputs (TREC coarse, 175 unique prompts, four label maps) and a cross-fitted class-offset correction. It reads three quantities: a change in pairwise AUROC that an offset cannot produce, a residual accuracy gap after the offset is removed, and κ_q, a ratio measuring how much the shift depends on the question. Neither candidate has a fatal flaw. I checked their key numbers against the bundle: the knapsack's 0.789 at both budgets, FP16's 0.680 under the identity map and 0.709 under renaming, and the 175 unique hashes. All of them match `context/PROJECT_recent.md` (12-02 10:57 entry) and `context/LEDGER.md`. I prefer A. It adds two things B lacks: a replication on fresh questions that tests whether the gain is a selection artifact, and an s0le negative control. B has the more careful measurement details, and those should be carried into the synthesis. My confidence in this ranking is moderate.

## Candidate A

**Fatal flaws:** none.

**Evidence problems**
- A says TREC coarse "carried about 59% of the HELMET deficit per Codex's earlier raw-output read" and cites `PROJECT_recent.md 12-01 15:15`. That entry does not contain the 59% figure. The figure comes from `context/LEDGER.md` (Dec 1 row "RAW1 and full-verdict comparison": "TREC coarse/fine explained ~59%/~70% of HELMET deficits"). The number is real, but the pointer is wrong.
- A calls Zhao et al. "arXiv:2102.09690, not re-verified in this session". This is honest and follows the citation rule. The ID is also the ledger's own citation for C-0020 and C-0024, so I do not suspect fabrication.

**Fixable weaknesses**
1. **Missing check that generation agrees with label scores.** The ledger notes for C-0020 require at least 95% agreement between greedy generation and the argmax over terminated-label scores before a *generated* gain can be attributed to label scores. A only checks that the identity-map argmax reproduces aggregate accuracies. That check is weaker: matching totals can hide item-level disagreement concentrated on exactly the items that produce the gain.
2. **κ_q is defined as an SD ratio.** A defines κ_q as SD of the question-dependent part divided by RMS. The ledger margin is 0.10 but the ledger does not fix the normalization. An SD ratio of 0.10 equals a variance ratio of 0.01, so the choice changes the verdict, and it must be frozen before any reading.
3. **How the offset is fitted.** A fits b to the knapsack's argmax decisions by cross-entropy. That is reasonable, but it differs from the "cross-fitted log-likelihood offsets" in the C-0024 prediction. A should state why it is equivalent or switch to the ledger form.
4. **The s0le control only partly works.** It is a null only at 5.762, where s0le equals FP16 (0.680). At 5.155, s0le's TREC accuracy is not shown to equal FP16, so there it is not a clean null.
5. **C-0025 decision overlap.** A ΔAUROC interval lying strictly between 0 and +0.02 satisfies the C-0025 prediction ("positive lower bound") and also the equivalence margin. A's table does not say how such a result is classified. The PI directive dated 12-02 already flagged this overlap.
6. **Proposal 2 has a narrow role.** Its prediction table separates only "selection artifact" from the other three hypotheses, plus a transfer test of b. That is a valid purpose. A should say plainly that it does not discriminate between C-0024 and C-0026 except by supplying the noise floor for κ_q.

**Unique value**
- **Fresh train-split replication (Proposal 2).** It directly tests a premise that every T01 hypothesis shares: that the 0.680 → 0.789 gain exists outside the verdict items that inspired the hypotheses. It also measures the κ_q noise floor and an A100-versus-L40S re-score difference.
- **"FP16 + best offset" ceiling** (quantity (d)): how much of the gain any constant bias could buy.
- **s0le as a negative control** against the offset fit absorbing noise.
- **Content-free prior probe (Proposal 3).** A correctly describes it as one-sided evidence for the mechanism.
- **Concrete GPU-hour figures** (0–3, about 12, about 1.5 L40S-h), each preceded by a one-item smoke test.

**Clarity:** good overall. The arm labels "finals:7 / finals:13" are explained. The "P-main" label in the Proposal 2 heading is never defined.

## Candidate B

**Fatal flaws:** none.

**Evidence problems:** none found. The numbers match the bundle. Predictions are tagged to `claims.jsonl` and match its text. B cites no papers.

**Fixable weaknesses**
1. **Only one proposal.** Up to three are allowed. B mentions the 500-question train-split replication but does not propose it, and explicitly declines to go to fresh questions. That leaves the selection-artifact explanation untested: the gain was found on the same verdict items now being explained.
2. **No negative control.** B has no s0le-versus-FP16 contrast to show that the offset fit does not produce spurious "explanations".
3. **Cost is not committed.** B gives "0 GPU-h, or time a smoke test" without a number for the rescoring branch.
4. **Moment estimator for the offset.** B estimates the offset as the mean centered score difference per class. That is consistent, but it is not the offset that best explains decisions. When shifts depend on the question, the mean shift can leave a residual accuracy gap that a decision-fitted offset would remove. B should state that this is intended, since κ_q then carries the C-0026 signal.
5. **Stage label.** "Advance to S7" should be checked against the engine's stage map. A refers to S2 for the follow-on stage.

**Unique value**
- **Generation-versus-label-score agreement check:** at least 95%, per arm and per map, plus a paired inspection of discordant items. This is required by the C-0020 notes.
- **Explicit κ_q normalization** (a variance-ratio form, with equal weight per class pair) and a rule that it is frozen beforehand, plus a repeated-score check for numerical noise.
- **Fixture 2 as "scale all FP16 scores ×2".** This is a clean known-answer case: ordering and argmax are preserved while the shift varies by question. It directly tests the failure mode where an offset is accepted on accuracy and AUROC alone.
- **Folds assigned by underlying question**, keeping all renamings of a question together, and refitting inside each bootstrap draw.
- **Explicit handling of the C-0025 overlap**, when the interval lies between 0 and +0.02.
- **Reporting per class pair**, so that opposing changes are not averaged away. The score matrix is shared with T02.

**Clarity:** B has no up-front list of the competing hypotheses and no confidence statement in its summary. Arm identities (which knapsack configs) are not named. Otherwise it is clear.

## Head-to-head

Both candidates have the same core design and neither has a fatal flaw. A is more useful for the next step because it tests the shared premise with a fresh-question replication, controls for spurious offsets with s0le, and gives concrete costs. B's main experiment is specified more rigorously. The synthesis should use A's structure and import from B:
- the 95% generation-agreement check;
- the frozen variance-ratio κ_q with its noise check;
- the ×2 scaling fixture;
- question-level folds that are refit inside each bootstrap draw;
- explicit classification of the 0 to +0.02 AUROC overlap.

```verdict
preferred: A
fatal:
  A: []
  B: []
fabrication_suspected:
  A: []
  B: []
```