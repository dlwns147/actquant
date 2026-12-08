**Summary.** Both candidates propose the same core experiment: a CPU-only re-analysis of the stored knapsack and s0le verdict outputs that keeps the point estimate and task weights fixed and changes only the resampling unit. s0le is the lowest-J pick from our prose search. Neither candidate has a fatal flaw, and I found no fabricated citations. Candidate A is more useful because its nested cluster ladder separates three dependence explanations and gives a numerical bar for "significance disappears". It also contains one arithmetic understatement and one misused piece of evidence, both fixable. Candidate B adds a sharper statistical point and a stronger synthetic sanity check, but it tests only one hypothesis against its negation, and it assumes verdict data at budgets where none exists.

I checked the bundle for:
- **The archived interval method.** `context/PROJECT_recent.md` (12-01 13:28) confirms that the interval comes from a paired item bootstrap.
- **TREC duplicates.** `context/LEDGER.md` confirms that TREC's 200 rows reduce to 175 (coarse) and 152 (fine) unique prompt hashes, and that `icctl_read2.py` used one joint cluster bootstrap for its contrasts. That ledger entry is G-0139 in the graveyard, closed as a forbidden why-ablation.
- **The 59% figure.** TREC accounts for about 59% of the HELMET deficit (LEDGER row "RAW1").
- **B's only citation.** arXiv:2411.00640 ("Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations") is in `knowledge/literature/refs.jsonl`, marked verified.

---

## Candidate A

**Fatal flaws.** None. The core proposal (P1) is admissible: it re-reads stored outputs of two intact arms, it is not a why-ablation, and it does not use any knapsack allocation.

**Evidence problems.**
1. **The duplicate design-effect bound is understated.** A says duplicates inside TREC (200 rows to 175) "give a design effect of at most about 1.14". With perfectly correlated duplicates, the design effect is Σm²/n, where m is each cluster's size and n is the number of rows:
   - Coarse, at the minimum spread (25 pairs plus 150 singletons): (150 + 25·4)/200 = 1.25, not 1.14.
   - Fine (200 to 152, i.e. 48 pairs): about 1.48.
   - Any larger clusters raise both values further.

   Because of this understatement, A's argument that "cross-task sharing or document-level dependence must contribute substantially" is weaker than stated. The 1.36 threshold on the macro is still the right bar. But TREC fine alone already exceeds 1.36 within its own task, so H-dup (C-0031 as stated) is more plausible a priori than A implies.
2. **P2 uses the wrong evidence for run-to-run noise.** A cites "L40S −6.06 vs stored −6.10" as evidence that run-to-run noise exists. That is a cross-hardware re-measurement (L40S against stored A100 output), not a same-GPU repeat. It does not support H-run on A100.
3. **P2's cost is unverified.** A labels its ~8 GPU-h estimate as its own guess from the ~35 A100-h power check, which is honest. But the estimate is not grounded.

**Fixable weaknesses.**
- H-run measures a different quantity. Item resampling estimates uncertainty over the population of questions. Run noise is measurement error on the same questions. Both can widen an interval, but H-run does not compete with C-0031's mechanism: C-0031 says repeated queries narrow the archived 5.155 GiB interval. P2 should be framed as complementary, which A partly does.
- U3 (clustering by source-document hash) needs a frozen definition of "document" per task before results are seen. For example: KILT uses shared Wikipedia passages, and LongBench usually has one question per context.

**Unique value.**
- The nested resampling ladder U0 to U3: rows, unique prompt hash within each task, normalized query shared across tasks, and source-document hash.
- H-doc as a separately falsifiable alternative.
- An explicit threshold: the interval must widen by a factor of at least 1.17, i.e. a macro design effect of about 1.36, before zero enters the 5.155 GiB interval.
- Sanity check (c): duplicate groups must have identical per-arm scores, and any mismatch is reported rather than averaged away.
- P3, a leave-one-family-out check at almost no extra cost.

**Clarity.** Good overall. "BCa" (bias-corrected and accelerated bootstrap interval) should be spelled out.

## Candidate B

**Fatal flaws.** None.

**Evidence problems.**
- **B asks for a report "at all ten archived memory budgets".** The enlarged HELMET-200 verdict exists only for four budgets (4.548, 5.155, 5.357 and 5.762 GiB; s0le rows 0/3/4/6 per the 12-01 10:38 ledger entry). At the other six budgets only HELMET-50 exists, so a mixed replay there would not be comparable. This is an unsupported assumption about what is stored, not a fabrication.
- The single citation is verified.

**Fixable weaknesses.**
- B has only one proposal. Its "competing explanations" table contrasts C-0031 with its own negation plus an inconclusive branch. It does not separate where the dependence comes from (duplicates versus shared documents), so a positive result would not say which resampling unit later verdicts need.
- It sets no quantitative threshold, design effect or widening factor.
- No CPU cost is given.

**Unique value.**
- The key statistical point: what matters is whether repeated queries favor the same arm, i.e. dependence in the paired differences. A query that is hard for both arms contributes little to the variance of the difference. A's 1.36 bar should be applied to the paired-difference design effect, not to raw scores.
- The draw-for-draw identity check: duplicate each synthetic row under its own query ID, and the clustered replicates must stay identical draw for draw. This catches accidental independent resampling even when the point estimate is correct.
- The pre-commitment to freeze query keys before looking at arm differences.
- The explicit note that equal weight per unique query would answer a different question.

**Clarity.** Readable. "Original sampling strata" is never defined.

## Head-to-head
A is more useful for T03's next step, which is a preregistered CPU replay. Its cluster ladder and its threshold of 1.36 can actually tell the dependence explanations apart. Its main error, the understated duplicate design effect, is a correction to one number, not to the design. The synthesis should take A's P1 and P3, correct the duplicate design-effect bound, and add three things from B: the paired-difference framing, the draw-for-draw synthetic check, and query keys frozen in advance. It should restrict the replay to the four budgets that have HELMET-200 data and run P2 only as an optional parallel item.

```verdict
preferred: A
fatal:
  A: []
  B: []
fabrication_suspected:
  A: []
  B: []
```