# Phase C′ faithfulness check: thread T10 synthesis (C-0039, error in answer-separating directions)

## Summary
I compared `synthesis.md` with candidates A and B, reviews R1 and R2, the C-0039 ledger entry, `STATE.yaml`, the CHARTER and the directives. The synthesis is mostly faithful. It keeps B's matched-donor contrast as the main follow-up. It folds in A's useful controls (TR, random and frequency-matched nulls, mean versus variance of the signed gap) as secondary readouts. It gives stated reasons for everything it drops, and it handles both fatal flaws the reviews raised. I am still not approving it, for two fixable validity problems:
- The preregistration's decision table does not cover every outcome, and its rows overlap.
- The synthesis says a literature search was run during synthesis but gives no record of it, which conflicts with the 12-02 directive that every research gap be checked against literature found in the session.

I am fairly confident in both problems. Both can be fixed with small edits.

## 1. Dropped items
Nothing substantive was dropped without a reason.
- **A's Proposal 1, the 13 fresh forward passes:** dropped because they duplicate E-0011 (the running C-0039 prose projection experiment). R2 gave this reason. A's controls are kept as secondary metrics.
- **A's Proposal 2, the labelled flip diagnosis:** dropped because choosing the first token where the two arms diverge uses the outcome to pick the measurement position, as R1 and R2 both said.
- **A's Proposal 3, the transfer of the pooled prose subspace to label subspaces:** kept as shortlist item 3. It has no prereg, but the synthesis says why it ranks lower.
- **Minor omission:** A's known-answer check (d) is missing from the prereg's checks. Check (d) required that a recomputed TR reproduce the archived TR ordering for s0le. The synthesis keeps only the archived rankings "where aligned data exist". This is not blocking.

## 2. Distortion or misattribution
I found none that matters.
- The definitions of the knapsack and s0le match the CHARTER: the knapsack is MCKP (multiple-choice knapsack) over per-layer sensitivities measured against FP16, and s0le is the search pick chosen with J, the divergence from FP16.
- Saying A "treats gap energy and projection energy as interchangeable" is fair. A wrote E_in with the Gram metric and then subtracted it from ‖δh‖² as if the remainder were orthogonal.
- R2's estimate of about 1 GPU-hour for a replay is credited to the review and marked unverified.
- SPEC rows in the hypothesis table stay SPEC.

## 3. Conflicts resolved by argument
Mostly these became resolving actions:
- a CPU fixture that doubles one row of the difference matrix;
- a paired ordering table placed next to the descriptive rank correlations;
- an inspection of the saved artifact schema.

Choosing projection energy over squared gap energy for the ledger prediction is partly an argument. But it follows the wording of C-0039 ("error energy in the subspace spanned by…"), and squared gap energy is kept as a control. I accept it.

## 4. Review flags
- **R1's two fatal flaws in A** (projection versus gap energy, and rejecting C-0039 on the six-configuration TR ranking) are both addressed.
- **R2's fatal flaw** (A duplicates E-0011) is addressed.
- **R1's fixes to B are adopted:** an explicit donor map in the fixture, a separate eligibility test, a count of shared competitors from 0 to 4, and a definition of the "reference answer".
- **R2's points are adopted:** the bias toward function words among eligible prefixes, and the ~1 GPU-hour fallback noted as outside this prereg.
- **Not adequately handled:** both reviews flagged that neither candidate checked the literature (12-02 directive). The synthesis answers with "A targeted literature search during synthesis did not establish priority… novelty remains unknown." It gives no queries, no papers found and no nearest prior work. That is an unverifiable claim of work done, and it leaves "novelty unverified" in place, which the directive forbids.

## 5. Machine-readable blocks and prereg admission
- No claims or graveyard block is emitted, and none is needed, since C-0039 stays hypothesized. No status is promoted without evidence.
- The `predictions` block is valid YAML and has metric, group, direction and threshold.
- Budget is 0 GPU-h, under the 64 GPU-h cap. Known-answer checks are present. `Depends on: E-0011` points to an existing running experiment.
- **Problem: the decision rule is incomplete and its rows overlap.**
  - *Gap:* suppose the full-sample reversal holds, both A−D intervals include zero, and the donor difference D is not negative at one budget. Row 3 does not apply, because it needs "both donor estimates retain an advantage". Row 4 does not clearly apply either: the contrast is not positive, and "differs across budgets" is never defined.
  - *Overlap:* if both intervals are below zero but the point estimates differ in size between budgets, Row 2 and Row 4 can both fire.
  - *Undefined term:* Row 3 does not say whether "retain an advantage" means a point estimate below zero or an interval below zero.
- **Non-blocking runnability risk:** if E-0011 saved only per-position scalar energies, which is what A's design would have stored, the prereg can only return "unassessable". The synthesis says so and routes it to an outcome. It would still be better to confirm the E-0011 schema before the prereg takes a queue slot.

## 6. Readability
The body is understandable to an outsider. TR, G-0084 (the spectral diagnostic beaten by its trace control), C-0024, S3 and S8 are all explained.

The brief is in English and has no tags, JSON or A/B labels. It says plainly that there is no audited result. Two gaps:
- It never says that novelty against the literature is unchecked.
- Its "Disagreements" section names only the TR-ranking dispute. It leaves out the projection-energy versus gap-energy disagreement, which both reviews raised and which decides the prereg's primary metric.

## 7. Research overview
The synthesis has no `research-md` block, so item 7 does not apply.

```verdict
approved: false
issues:
  - "Prereg decision table is not exhaustive and overlaps. Define 'differs across budgets' and define 'donor estimates retain an advantage' (point estimate or interval below zero). Add a row for the case where the full-sample reversal holds, both own-minus-donor intervals include zero, and the donor difference is not negative at one or both budgets. Make Row 2 (both intervals below zero) take precedence over Row 4, so that one outcome cannot fall into two rows."
  - "The Knowledge-updates section says a targeted literature search was run during synthesis but gives no queries, papers or nearest prior work, and concludes 'novelty remains unknown', which the 2026-12-02 directive forbids. Either list the search queries and any located papers with exact titles and arXiv/doi ids (or 'no relevant result found' for each query), or state plainly that no search was performed and that the gap check is outstanding. Say the same in the brief."
  - "Brief 'Disagreements' omits the disagreement over the primary metric: orthogonal projection energy versus squared logit-gap energy. Add one sentence saying which was chosen for the ledger prediction and why: C-0039 is worded as energy in the spanned subspace, and gap energy is kept as a control."
```