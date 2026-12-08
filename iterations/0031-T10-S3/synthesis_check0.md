Status: I've read all inputs and checked the synthesis against the candidates, the reviews, the ledger and the archived log. My faithfulness review follows.

# Phase C′: faithfulness check of the iteration-31 synthesis (thread T10, C-0039)

## Summary

The synthesis covers C-0039: the hypothesis that at 5.155 and 5.762 GiB the knapsack allocation has more total final-hidden-state error than `s0le` (the project's J-search pick) but less error in the span of answer-minus-competitor unembedding differences. It is mostly faithful. It keeps candidate A's distinction between logit-gap error and projected energy. It keeps candidate B's archived TR (total centred-logit squared error) readings and B's boring rivals: noise, outliers, position effects and confidence mixing. It handles both reviews' main objections correctly. Those were R1's point that A left out archived evidence and a boring hypothesis, and R2's point that B's K-sweep sign-crossing cannot identify prefix specificity. Claim IDs, citations and syntax are valid.

I still reject it, for three reasons:
- **A misreported number.** The synthesis assigns the archived quartile concordances to the wrong quartiles.
- **No discrimination table.** S3 requires a hypotheses × measurements table, and both candidates' tables were replaced without a stated reason.
- **An unreadable ledger entry.** The C-0057 falsifier keeps the wording both reviews asked to fix.

All three are easy to fix. I am fairly confident in each finding because I checked them against `context/PROJECT_recent.md`, `knowledge/claims.jsonl` and `experiment/prereg.md`.

## 1. Dropped items

- **Both discrimination matrices were dropped without a stated reason.**
  - The S3 stage requires a table with hypotheses as rows, candidate measurements as columns, and predicted outcomes in the cells.
  - B's table had eight measurement columns. M0 is the archived top-two squared margin error (dm²). M1 is own-span vs total energy, M2 is own-minus-donor, M3 is the K-sweep, M4 is margin quartiles, M5 is position deciles, M6 is the trimmed total and M7 is the bootstrap interval. A's table had four columns.
  - Section 5 of the synthesis is titled "Ranked shortlist and discrimination table". Its columns are "distinctive prediction / falsifier / prior". That is a list of hypotheses, not a matrix, so the reader cannot see what each measurement predicts under each hypothesis.
  - The most decision-relevant content of the lost matrix was R1's highlighted point. Every rival except own-competitor protection predicts an own-minus-donor contrast of about 0, so E-0018 (the matched competitor-substitution test) separates only one hypothesis from the rest. The synthesis keeps only a weaker sentence: E-0018 "cannot distinguish all the explanations for a surviving advantage".
  - "Crossing location" is listed under Dropped, but that removes one interpretation of one column. It does not justify dropping the whole matrix.
- **The single highest-value measurement is only partly named.** The stage asks for the single measurement with the highest discriminative power per GPU-hour. The synthesis names E-0018's Q (own-minus-donor projected-energy difference) "for prefix specificity". By its own analysis, Q separates rank 2 from ranks 3–8 at most. The synthesis should either say which measurement separates the most hypotheses per GPU-hour, or explicitly say that prefix specificity was chosen as the target and why.
- **Minor, not blocking: B's parking-lot item is gone.** B parked the "dark-space" route, meaning intermediate-layer retrieval directions, as overlapping thread T06 (key precision and retrieval loss) and the main-thread retrieval hypotheses C-0043, C-0054 and C-0055. The synthesis cites the paper but drops the note about overlap with other threads.

## 2. Distortions and misattributions

- **Quartile numbers are mis-mapped.** Section 2B says: "In the third and fourth confidence quartiles it was 0.54/0.38 and 0.50/0.55, respectively."
  - The archived log entry (12-02 04:10, H1 token-level test) gives Q3 = 0.54 at 5.155 and 0.50 at 5.762, and Q4 = 0.38 at 5.155 and 0.55 at 5.762.
  - B grouped these numbers by budget ("0.54 / 0.38 at 5.155 and 0.50 / 0.55 at 5.762"). The synthesis's "respectively" groups them by quartile instead, which assigns Q3 the values 0.54 and 0.38.
  - This changes the evidence for C-0060 (confidence redistributes error across positions). The synthesis wording implies Q3 fell from 0.54 to 0.38 between budgets. In fact Q3 held at 0.54 and 0.50.
- **Everything else matches the sources:**
  - TR: 151,600 vs 142,700 at 5.155 GiB and 68,790 vs 66,570 at 5.762 GiB.
  - Concordance: unweighted dm² 0.36 / 0.41 vs J 0.31 / 0.45, and the J-like weighting at 0.05.
  - The E-0018 cap: 0 additional GPU-h and 24 CPU wall-clock hours. Its unassessable condition: fewer than three common documents.
  - C-0003: the five-arm oracle trails the knapsack by 1.01 / 0.92 macro points.
  - Prior labels are attributed to the correct candidate.
  - No speculation is promoted to fact.

## 3. Conflicts resolved by argument

- **Exchange vs K-sweep.** The conflicts table correctly turns this into an action: run both on the stored errors, inspect the manifest first, and report projected energy and answer-anchored gap error. The brief's line "Only the exchange directly tests prefix specificity" is backed by R2's identifiability argument, which the synthesis restates under Dropped. That is acceptable.
- **Prior disagreement on C-0039 (A medium, B low–medium).** This is resolved by an action: a zero-GPU read of the archived pair-specific dm². Good.

## 4. Review flags

- **R1's fatal flaws for A** were the missing TR/dm² evidence and the missing boring hypothesis. The synthesis fixes both by importing B's material.
- **R2's fatal flaw for B** was that the location of a sign crossing cannot identify mechanism. The synthesis demotes the sweep to a descriptive measurement.
- **R1's fixable points are handled:**
  - Run the sweep as both ‖P_K e‖² and answer-anchored gap error.
  - H4 is untestable inside a 512-token window.
  - Tag the crossing thresholds as speculative.
  - The panel-concordance inconsistency.
  - The "later positions" over-reading of arXiv:2610.23182.
- **R2's fixable points are handled:** document resampling vs calibration draws, and reporting the two trims separately.
- **Not handled: the C-0057 falsifier wording.** Both R1 and R2 flagged A's falsifier wording as hard to parse ("a resolved contrast favoring substitution at either budget falsifies the directional prediction at both budgets taken together"), and R2 proposed a rewrite. C-0057's `falsified_by` keeps essentially the old wording: "…contradicts the predicted direction at both budgets taken together."

## 5. Machine-readable blocks

- **IDs:** C-0057 to C-0063 are sequential from the given next free ID. All new claims are `hypothesized` with empty evidence, and none is marked supported or refuted. The JSON is valid.
- **refs-jsonl:** all eight entries are in `knowledge/literature/refs.jsonl` as verified. That includes HELMET, LongBench and Lost in the Middle, which appear only in the research-md block.
- **Threads block:** valid.
- **Prereg:** none is required at S3.

## 6. Readability for an outsider

- **C-0057 statement:** "conditional on the full-sample energy reversal" is not defined inside the ledger entry. It should be written out: "conditional on E-0011, the full-sample prose projection experiment, establishing higher total but lower own-competitor projected energy for the knapsack at both budgets". The falsifier wording is the issue already described in section 4.
- **C-0060 statement:** it presupposes "the knapsack's pooled projected-energy advantage", which is not established. It should say "if the knapsack has a pooled projected-energy advantage…". This is minor.
- **Brief:** it has all its sections, is in English, and has no tags, JSON or A/B labels. "Full-sample energy ordering" under "What would prove it wrong" is not explained; half a sentence would fix it. Otherwise nothing in it is stronger than the body supports.
- **Body:** IDs, J, TR, FP16, recipient/donor and panel concordance are all defined at first use. Good.

## 7. Research overview

- **"What is established":** it cites only three verified papers and says plainly that no audited experiment establishes a project mechanism. That is correct.
- **Hypothesis status:** C-0039 and C-0057 to C-0063 are labelled hypothesized or reasoning-only.
- **"Tried and dropped":** it summarizes graveyard families rather than silently dropping them.
- No problems found.

```verdict
approved: false
issues:
  - "Section 2B mis-maps the archived H1q quartile concordances: the log gives Q3 = 0.54 (5.155) / 0.50 (5.762) and Q4 = 0.38 (5.155) / 0.55 (5.762), but 'In the third and fourth confidence quartiles it was 0.54/0.38 and 0.50/0.55, respectively' assigns 0.54/0.38 to Q3. Restate by budget or by quartile with the correct values."
  - "The S3-required discrimination table (rows = hypotheses, columns = measurements, cells = predicted outcome) is missing: both candidates' matrices (B's M0-M7, A's donor/random-span columns) were replaced by a prediction/falsifier/prior list without a stated reason. Add a matrix covering at least archived dm2 (M0), own-vs-total energy (E-0011), own-minus-donor (E-0018), the K-sweep in both projected-energy and answer-anchored-gap forms (descriptive), margin-quartile strata, absolute-position profile, trimmed total, and document-bootstrap interval, including the point that every rival except own-competitor protection predicts an own-minus-donor contrast near zero."
  - "Name the single measurement with the highest discriminative power per GPU-hour across all eight ranked explanations, or state explicitly why the choice is restricted to prefix specificity (E-0018's Q separates only rank 2 from the rest)."
  - "C-0057 falsified_by keeps the wording both reviews flagged as unparseable ('contradicts the predicted direction at both budgets taken together'); rewrite as an observable result, e.g. 'If the knapsack-minus-s0le projected-energy advantage is resolvably larger with borrowed competitors than with each prefix's own competitors at either budget, the predicted extra own-competitor advantage at both budgets fails.' Also define 'the full-sample energy reversal' in the C-0057 statement (E-0011 establishing higher total but lower own-competitor projected energy for the knapsack at both budgets)."
  - "Non-blocking: in the brief, explain 'full-sample energy ordering'; in C-0060, make the pooled projected-energy advantage conditional rather than presupposed; restore B's parking-lot note that the dark-space retrieval route overlaps thread T06 and main-thread retrieval claims C-0043/C-0054/C-0055."
```