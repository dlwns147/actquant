I've checked both candidates against the ledger and graveyard. Here is the review.

# Blind review: Stage S3 (competing hypotheses) for C-0011, C-0014 and C-0029

**Summary.** I read both candidates and checked them against the charter, the PI directives, the claim ledger and the graveyard. A's facts match the ledger, and so do the parts of B's I could check. Neither candidate fabricates a citation. Both skip the literature search that the 2026-12-02 directive requires before a hypothesis counts.

- **Candidate A** is more complete and fits the stage brief better. It has two "boring" hypotheses and four mechanism hypotheses aimed at where the knapsack actually wins at the target budgets: class and answer-identity decisions. Its expensive measurement, the uniform sample, uses up fresh verdict items and ignores an earlier cost estimate in the graveyard.
- **Candidate B** gives sharp within-item signatures. But its three causal hypotheses are all about retrieval in json_kv. The archived per-task table shows that json_kv is not where the knapsack wins at 5.155 or 5.762 GiB, so they cannot explain the C-0011 target gap.

I prefer A with moderate confidence.

## Fact check against the ledger

These facts were checked directly:

| Fact in a candidate | Ledger entry | Result |
|---|---|---|
| A, F5: on TREC coarse, knapsack 0.789 vs FP16 0.680 | C-0008 (TREC coarse accuracy by arm) | Matches |
| A, F6: s0le has +0.021 [+0.005, +0.037] more same-class persistence | C-0013 (R17 label-renaming result) | Matches |
| A, F4: no metric-free uniform sample was ever verdict-scored | C-0004 | Matches |
| A cites Calibrate Before Use, arXiv:2102.09690 | `knowledge/literature/refs.jsonl` | Listed; A says openly that it was not re-fetched this session |

The other F-tags (C-0001, C-0002, C-0003, C-0005, C-0006) were matched to the charter's §4/§6 figures, not to the claim records themselves.

Three graveyard entries matter for this review, and neither candidate cites the first two:

- **G-0141 (full task table and family re-score).** The knapsack's large json_kv gain (+19.0 points) appears only at 4.548 GiB. The per-task gains that survive Holm correction (a multiple-testing correction) are trec_fine +7.9 at 5.155 GiB and trec_coarse +9.7 at 5.762 GiB.
- **G-0091 (R15 archive witness test).** It forecast about 1% prevalence of knapsack-beating configurations and a cost of about 300 A100-hours. It was not run because of that cost.
- **G-0137 (format-failure explanation).** Closed because ordinary wrong answers dominated the target cells.

## Candidate A

**Fatal flaws.** None that invalidate the hypothesis set. One design flaw would invalidate the plan if left as written:

- **M2, the uniform sample, spends fresh verdict items on exploration.** A proposes scoring about 24 configurations per target on the fresh six-task verdict, then fitting H4's per-module thresholds on those scores (M5). That uses benchmark data to shape a search rule, which the charter forbids. It also uses up the scarce fresh items the prospective trial needs. Fixable: split the fresh items before any scoring, or use regenerated items for M2 only.

**Evidence problems.**

- **No literature search.** A says so honestly, but the 2026-12-02 directive forbids "novelty unverified". H3 and H6 cannot go forward until it is done.
- **The H1 evidence line is soft.** It cites "LEDGER (no such entry found)" as evidence that no accounting mismatch was ever reported. G-0143 actually shows overspend checks were made ("attention hybrid overspent by .020 GiB"), which supports a low prior more directly.
- **G-0091 is missing.** M2's cost is called "unknown" and the H2 prior is "medium". The graveyard already holds a forecast of about 1% prevalence and about 300 A100-hours for a related archive test. Both the cost and the prior should engage with that entry.

**Fixable weaknesses.**

- **H3 and H6 depend on the historical panel.** Their falsifiers need the archived four-budget sign pattern (F1). That panel is already over-used (charter §6) and is only fit to reject. A should say that a match on it is weak support and a mismatch is a valid rejection.
- **H2's falsifier is arbitrary.** "Standard deviation under 0.3 macro points" is not derived from anything. It should come from the paired noise floor measured in C-0023 (paired variance limits the joint verdict).
- **H5 overlaps with threads T01 and T02** (the TREC-coarse mechanism). The FP16-overlap check M3 should first confirm that FP16 verdict outputs exist outside TREC, Banking77 and Clinic150. A flags this.
- **No retrospective upper bound.** The directive asks for one before any selector proposal. A gives none for the H3 and H6 metrics.

**Unique value.**

- H1, the zero-GPU memory-accounting gate.
- H3, which splits hidden-state error into a part that can change the answer and a part that cannot. It is aimed at the class-decision locus that G-0141 and C-0013 identify at the targets.
- H6, a shuffle-invariance score with no FP16 reference.
- M4, a single L40S probe that reads H3 and H6 from the same forward passes.
- An explicit thread split.

**Clarity.** Good overall. A few terms need a one-line definition: "top-k competitor unembedding-difference subspace" and "J-pool arms" (arms whose configurations were selected by J).

## Candidate B

**Fatal flaws.**

- **Hypotheses 1–3 explain the wrong cells.** Address collision, obsolete value and premature termination are all mechanisms for retrieval or exact-match answers. G-0141 shows that at the two target budgets the knapsack's surviving gains are on TREC classification, not json_kv. The json_kv gain exists only at 4.548 GiB. B half-concedes this: the json_kv evidence "identifies neither collisions nor their presence at the target budgets". As explanations of C-0011's target gap, these three hypotheses lack a link to the cells that matter.
- **No real "boring" hypothesis about the mechanism.** Hypothesis 4 (panel composition) is an evaluation artifact, but it is the existing claim C-0036 (does the six-task subset reproduce the eight-family contrasts), not a new hypothesis. Memory accounting, variance and small-pool explanations are never considered.

**Evidence problems.**

- **No literature search.** Same as A.
- **Nearest previous attempt not named for hypotheses 1 and 2.** The 2026-12-02 directive requires it. Hypothesis 3's attempt to revive G-0137 is argued but not demonstrated: the cited audit found ordinary wrong answers dominant, and B offers no new observation that contradicts that.
- **No fabrication found.**

**Fixable weaknesses.**

- **No retrospective upper bound** before proposing a lowest-error-probability selector over a candidate pool.
- **Unspecified pool.** The "predeclared pool of intact, budget-feasible configurations" has no stated generator. Under G-0091's forecast, such a pool may contain no winner at all.
- **Missing cost.** No GPU-hour estimate is given.

**Unique value.**

- The crossed, paired synthetic retrieval design: payload exchange, order reversal and first-wrong-token classification. It separates three mechanisms from one generated trace per query, which is an elegant within-item discrimination.
- It belongs in the parking lot, or in a 4.548 GiB thread, where json_kv does drive the trade.

**Clarity.** Dense. "s0le" (the project's J-search pick) is never defined, and each table cell packs several claims. The opening hedges are hard to parse.

## Head-to-head

A is more useful for the next step:

- Its hypotheses cover the cells where the knapsack actually wins at the targets.
- It includes cheap gates: memory recomputation and the FP16-overlap check.
- It gives a concrete, inexpensive GPU probe (M4).

B's discrimination design is clever, but it tests mechanisms for json_kv, which drives the 4.548 GiB trade, not the targets. The synthesis should take A's set, fix M2's fresh-item use and engage with G-0091, and keep B's crossed retrieval design as a separate low-priority thread.

```verdict
preferred: A
fatal:
  A: []
  B: ["Hypotheses 1-3 are json_kv retrieval mechanisms, but archived per-task results (G-0141) locate the knapsack's target-budget gains on TREC classification, not json_kv", "No boring hypothesis beyond restating existing claim C-0036 (memory accounting, variance and small-pool explanations not considered)"]
fabrication_suspected:
  A: []
  B: []
```