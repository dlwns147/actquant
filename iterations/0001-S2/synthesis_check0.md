# Phase C′: faithfulness check of `synthesis.md`

**Inputs read:** `candidates/A.md`, `candidates/B.md`, `reviews/R1.md`, `reviews/R2.md`, `synthesis.md`, CHARTER, directives, STATE, `claims.jsonl`, and `graveyard.jsonl`. I also checked a sample of the source files the synthesis cites: `R9_codex.md`, `R18_review_by_codex.md`, `PROJECT_recent.md` and `LEDGER.md`.

## What holds up

- **Coverage.** All eight candidate items appear: A's P1–P6 and B's two questions. P5 and P6 are kept as secondary diagnostics and the shortlist says why.
- **Cited numbers I checked against their sources:**
  - The R9 standard error is a pooled figure over ten budgets, six of them on HELMET-50 (`R9_codex.md:5`). [OBS]
  - R18 RAG at 5.762: 22 items favour the knapsack and 15 favour `s0le`, so 7 net out of 800, with p = .324. Knapsack gold-span log-prob is lower on all four tasks. The scorer credits the first listed answer and accepts aliases by substring. (`R18_review_by_codex.md:1,32,49`) [OBS]
  - J concordance is 0.60 / 0.31 / 0.88 / 0.45, and "All 7 pairs at 4.548 right for both" (`PROJECT_recent.md`). [OBS]
  - The R17 figures match C-0012 and C-0013. [OBS]
- **R1's fatal flaw in B.** The RAG reversal is non-significant. The synthesis handles this: it puts the 22/15, p = .324 counts beside the task means and drops the "established reversal" premise.
- **Reviewer fixes carried through.** The synthesis keeps:
  - R1's point that P1 used the wrong contrast's SE, now reported as power over a range of paired correlations;
  - R1's point that P2's gate ignores paired item noise;
  - R1's point that a 32K run is only *at* Qwen3's boundary, not past it;
  - R2's joint resampling, seed-by-allocation contrast, deployed-memory check and incumbent repeat scores.
- **Conflicts become actions.** The section 3 table turns the main reviewer disagreements into checks that would resolve them.
- **One citation checked by search.** arXiv:2608.15046 does report "changing the calibration draw was sufficient to reverse the observed method ordering in 5 of 8 confirmatory cells" with five paired seeds. The synthesis's [FACT] tag is supported, and R2's correction holds against R1's "could not confirm."
- **Machine-readable blocks.** IDs run C-0014 to C-0019, starting at the given next free ID. All six are `kind: question`, `status: open`, so nothing is marked supported or refuted. Parents point to existing claims. All eight refs were named by a candidate or a reviewer. My script to parse the blocks was not permitted to run, so the JSON was checked by eye only.

## Faithfulness problems

1. **R1 is misattributed in "Dropped", row 2.**
   - **What the synthesis says:** the "Fatal identification flaw" in P2 is cited to both `[OBS:reviews/R1.md] [OBS:reviews/R2.md]`.
   - **What R1 says:** "None found" for fatal flaws in A. On P2 it flagged only the raw-range gate, as a fixable weakness. It listed P2 as "one of the few hypotheses that could explain about 100 failures at once" under unique value that should survive.
   - **Effect:** the reviewers disagree here. Only R2 called it fatal. The synthesis presents a consensus that does not exist, and settles the conflict by siding with R2. The "~100 failures" inference was tagged [SPEC] in A, so it should be *parked pending* the seed-by-allocation contrast in C-0015, not listed as killed.
2. **R2 is mislabelled in "Dropped", row 1.**
   - R2's fatal list for A covers only the headroom/MDE-as-bound inference.
   - The freshness point ("three families have exhausted all fresh items") was an R2 evidence problem, not a fatal flaw. The row should say which part came from which category.
3. **P2's motivating evidence was dropped without a reason.** Only the MAD 1.10 vs 1.08 result survives. Missing:
   - between-config variance only 1.2–2× paired item noise from 5.155 up (confirmed in `PROJECT_recent.md`);
   - random head splits spanning 0.62 / 0.57 macro;
   - sgap losing 2.54 macro at 0.001 ln J from the minimum;
   - `s0le`'s non-monotone trec_coarse, 72.6 / 74.9 / 78.3 / 69.1, which R1 named as a fair motivating observation.

   These are the observations C-0015 rests on.
4. **Wrong source tag for AUDIT1.** "AUDIT1's evidence-gain versus label-bias question" is tagged `[OBS:context/codex_rounds/R17_claude_poc.md]`. That hypothesis is in `context/PROJECT_recent.md`, line 36, the 12-02 entry. R1 cited the two files separately.
5. **R1's critiques of B were dropped without a reason.**
   - The TREC test is probably underpowered: about 175 unique questions over 6 coarse classes, so few questions per class pair. The synthesis reduces this to "sparse pairs", with no power estimate requested.
   - Both B problems are anchored on the knapsack-vs-`s0le` target cells, even though J is near chance across all arm pairs (AUDIT1).

   Either keep them, for example by asking for a per-pair count and power before the 0 GPU-h read, or say why they were dropped.

## Minor (not grounds for rejection alone)

- **RAG row wording.** "Mean first-listed-gold log probability fell on all four RAG tasks" should say "the knapsack's … was lower than `s0le`'s." As written, it reads like a change across budgets.
- **`matrix-csv` columns.** Each row has 8 fields, but `knowledge/literature/matrix.csv` has 9 columns, ending in `added_iter`. Either confirm the engine fills that column or add it.

```verdict
approved: false
issues:
  - "Dropped row 2: remove the [OBS:reviews/R1.md] attribution for the 'fatal identification flaw' in P2. R1 found no fatal flaw in A, flagged only the raw-range gate as fixable, and listed P2's possible common explanation of ~100 failures as unique value. State the R1/R2 disagreement and mark the [SPEC] inference as parked pending C-0015's seed-by-allocation contrast, not dropped as fatal."
  - "Dropped row 1: separate R2's fatal item (headroom/MDE treated as a feasibility bound) from the fresh-item claim, which R2 raised only as an evidence problem."
  - "A·AWQ row: restore P2's motivating observations or give a reason for dropping them: between-config variance only 1.2-2x paired item noise from 5.155 up (PROJECT_recent), head-split range 0.62/0.57, sgap -2.54 at 0.001 ln J from the minimum, and s0le trec_coarse non-monotone 72.6/74.9/78.3/69.1 (named by R1)."
  - "B·TREC row: re-tag AUDIT1 hypothesis (2), evidence gain vs label bias, to context/PROJECT_recent.md (12-02 entry), not R17_claude_poc.md."
  - "B·TREC row: carry R1's power concern (~175 unique questions, 6 classes; require per-class-pair counts and a power estimate before the 0 GPU-h read) and R1's anchoring critique (both B problems target the knapsack-vs-s0le cells while J is near chance across all arm pairs), or state why they were dropped."
  - "B·RAG row: state that it is the knapsack's mean first-listed-gold log probability that was lower than s0le's on all four tasks."
  - "matrix-csv: rows have 8 fields vs the 9-column header (added_iter). Add the field or confirm the engine fills it."
```

Sources:
- [Certifying Compressed Language Models: An Audit and a Statistical Toolkit (arXiv:2608.15046)](https://arxiv.org/pdf/2608.15046)
- [Research papers listing for 2608.15046](https://www.roboticscenter.ai/research/papers/certifying-compressed-language-models-an-audit-and-a-statistical-toolkit-2608)