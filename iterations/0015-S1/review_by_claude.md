# Phase B: blind review of candidates A and B (S1, iteration 15)

**Summary.** I checked both candidates against `CHARTER.md`, the directives, and the ledger entries they cite: C-0036 through C-0045, plus graveyard entries G-0065, G-0083, G-0137 and G-0141. Neither candidate cites any external papers, so there are no citations to fabricate. The ledger IDs they use exist and are described accurately, with one exception in B. Neither candidate has a fatal flaw. I prefer A. Its zero-GPU read covers more focus claims, and it can decide whether the conditional retrieval probe needs to run at all. B's synthetic probe uses retrieval prompts only, but the archived evidence places the target-budget gap in TREC classification. I am moderately confident in this preference.

---

## Candidate A

A proposes three things:
1. **Zero-GPU decomposition of stored outputs.** It tests C-0036 (does the six-task panel preserve the sign of the contrast?), C-0041 (does compression correct FP16 errors?) and C-0045 (early stop after a correct prefix), and it measures json_kv's share of the gap.
2. **L40S matched-prefix logit probe.** It compares C-0039 (error inside the answer-discriminating subspace) with C-0042 (answer stability under shuffles), with total error as the null.
3. **Crossed synthetic retrieval probe for C-0043 (key collision).** It runs only if proposal 1 shows json_kv matters at the target budgets.

**Fatal flaws.** None.

**Evidence problems.**
- **C-0036 labels are reversed or ambiguous.** The prediction table lists "C-0036 true → six-task weighting flips or nulls the target sign." In the ledger, C-0036 is a *question*: does the six-task macro keep the eight-family sign? A "yes" means the sign is *preserved*. A's labels read as the reverse, unless A means the "panel-composition hypothesis" from the claim's notes, and A doesn't say which. The synthesis must restate this row in the ledger's own terms.
- **One sanity-check number is wrong.** A expects in-subspace energy of "about rank(U)/d_model … roughly 4/4096." Five gold-minus-competitor difference vectors span rank 5 (generically), so the expected fraction is about 5/4096. This is minor, but a known-answer check with the wrong constant can pass or fail wrongly.
- **Step (c) of proposal 1 may lack the data it needs.** It computes "EOS logit minus next-gold-token logit" at the stop position from stored logits. The charter only says logit passes are stored under `search/save/logit/`. It doesn't say they cover every generated position of every task. If they don't, step (c) reduces to string matching. String matching cannot tell a model-emitted end-of-sequence from a max-length cutoff, which is the point B makes correctly. A should name this as a precondition.
- **The "4–8 GPU-h" estimate is unmeasured.** A labels it as reasoning only, which is correct.

**Fixable weaknesses.**
- **C-0037 (memory miscounting) is set aside** as "not an experiment," yet it is a focus claim and costs 0 GPU-h. A does say it should run alongside proposal 1 as a validity gate. That is the right instinct, but it needs a concrete procedure, and B supplies one.
- **C-0041 overlaps thread T09's scope.** A acknowledges the overlap and hands the result to T09, which is acceptable.
- **Proposal 2's four-budget sign test has a chance rate of 1/16.** A acknowledges this. Adding a per-prompt discordance analysis (B's idea) would strengthen it.

**Unique value.**
- A full predictions table in which C-0036, C-0041, C-0045 and the retrieval-relevance question each give a different readout of the same stored files.
- Proposal 3 is gated on json_kv's share at the targets, grounded in G-0141's per-task table: TREC fine +7.9 at 5.155 GiB, TREC coarse +9.7 at 5.762 GiB, and json_kv only significant at 4.548 GiB.
- Synthetic ICL and classification prompts for the decision-geometry probe, which match where the target gap actually lives.
- Three known-answer checks for the projection: self-comparison gives zero, isotropic noise matches the expected fraction, and noise planted inside U lands fully in-subspace.
- The FP16-wrong count, fraction and contribution, reported jointly.

**Clarity.** The text is generally clear and IDs are defined. Two exceptions: "material share" in step (c) is never quantified, and "CRF" is expanded but "R6 crossed-context M" is not.

---

## Candidate B

B proposes three things:
1. **Byte recount for C-0037.**
2. **Six-task versus eight-family re-score for C-0036.**
3. **A 32-prompt synthetic retrieval probe for C-0039 against C-0042,** analysed on discordant prompts.

**Fatal flaws.** None. One design problem comes close: proposal 3 uses only "synthetic 16K prompts with unique keys and single-token payloads," which is a retrieval task. G-0141 shows the target-budget gains surviving per-task correction are in TREC fine and coarse, which are classification tasks. A decision-geometry probe that never shows the model a classification decision may say little about why the knapsack wins at 5.155 and 5.762 GiB. Because the probe is cheap this is not fatal, but it makes a null result hard to interpret.

**Evidence problems.**
- **C-0042 is misdescribed** as "answer stability under order-preserving changes in meaning." The ledger defines it as agreement across shuffles that leave the correct answer unchanged, which are order-*changing* and answer-*preserving*. The design that follows is correct, but an outsider reading the target line would be misled.
- **The first sentence carries an `[OBS:CHARTER.md]` tag for something the charter doesn't say.** The tag covers "Whether that is an equal-memory comparison can be checked without model inference." The charter supports the archived contrasts, not this claim. It is a minor misuse.

**Fixable weaknesses.**
- **Proposal 3 has little statistical power.** 32 prompts × 2 orders will produce very few discordant prompts where exactly one arm is correct. B admits the outcome may be "too few to resolve." The synthesis should raise the count, since compute is plentiful under the 12-03 directive.
- **C-0041 and C-0045 get no test,** although C-0045 is parked by its own revival rule. B's argument that a truncated string can't separate end-of-sequence from a length cutoff is correct and worth keeping.
- **There is no `brief` block,** so the PI has no plain-language summary.
- **The ranking is not argued.** B ranks the byte recount first because it has "no sampling error," but never weighs the recount's probability of a decision-changing result. The 0.5 % threshold would need a gross packing bug.

**Unique value.**
- A concrete, hand-countable byte-recount procedure for C-0037: an odd number of 4-bit codes, a partial quantization group, a padded mask, and a budget set at the hand count and then one byte lower. It covers every memory component and keeps integer bytes until reporting. This should survive as the validity gate.
- In proposal 2, clusters are resampled jointly across arms, panels and budgets, with a zero-difference known-answer check.
- The analysis on discordant prompts ("on prompts where the two diagnostics favor opposite arms, which arm is correct?") is a sharper discriminator than A's aggregate sign test.
- The point that stop-decision evidence needs more than decoded strings.

**Clarity.** Mostly clear. Problems: the opening "winning budgets" and "controls" are not defined until later, and a `[INFER]` tag on every paragraph adds noise without separating anything.

---

## Head-to-head

A is more useful for the next step. Its single zero-GPU read discriminates among more focus hypotheses (C-0036, C-0041, C-0045, and json_kv's relevance). It gates the retrieval probe on archived evidence, and its decision-geometry probe uses prompt types that match the TREC-located target gap. B contributes two pieces the synthesis should adopt: the byte-recount procedure as a validity gate, and the analysis on discordant prompts. The synthesis should also fix A's C-0036 labels and its 4/4096 constant, and state its dependence on logits being stored for every generated position.

```verdict
preferred: A
fatal:
  A: []
  B: []
fabrication_suspected:
  A: []
  B: []
```