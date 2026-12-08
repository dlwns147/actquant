C-0039 (the hypothesis that compression preserves directions separating likely answers despite increasing total hidden-state error) remains untested. E-0011 (the running projection experiment on non-benchmark prose) already tests its predicted ordering at both target memory budgets. [OBS:knowledge/claims.jsonl] [OBS:STATE.yaml] The highest-ranked follow-up holds each measured error fixed and changes only the competitor directions used to score it. This distinguishes two explanations for the same ordering at zero additional GPU-hours if the required states were saved. [INFER]

## Convergent

- Both candidates use the same Qwen3-8B prose prefixes for the knapsack allocation, the existing search-selected allocation called `s0le`, and their shared 16-bit floating-point reference (FP16). The “answer” on prose is the reference model’s highest-ranked next token. The five competitors are the next five tokens in that ranking, fixed across allocations. No benchmark label is needed. [OBS:candidates/A.md] [OBS:candidates/B.md]
- Both ask whether the knapsack has larger total error but smaller error in the directions separating that answer from its competitors at **both 5.155 and 5.762 GiB**. Errors are relative to FP16, and the comparison is knapsack minus `s0le` at equal memory. The claim also predicts larger error in the orthogonal remainder. Neither candidate reports a measured reversal. [OBS:knowledge/claims.jsonl] [OBS:candidates/A.md] [OBS:candidates/B.md]
- Both use a change of comparison directions to interpret the measurement. Random directions test whether the observed fraction is unusual for a subspace of its rank. Another plausible competitor set for the same answer tests whether the *particular competitors at the current prefix* matter. These controls answer different questions. [INFER]

## Divergent

**B — Match on the answer before replacing competitors.** For each recipient prefix, use all other prefixes in the same document with the same reference answer and numerical rank but a different competitor set. Every answer-minus-competitor direction retains the common answer’s output-weight vector. Weight donors equally within each recipient, then average recipients within documents. Holding the recipient errors fixed makes a change in score attributable to the substituted span on the eligible sample. Frequent tokens may dominate that sample, so report coverage, token composition and competitor overlap. [OBS:candidates/B.md] [INFER]

**A — Compare geometry with logit fidelity.** With available archived configurations, report Kendall rank correlation between projected energy and TR, the archived full-vocabulary centered-logit mean squared error. Reproduce the archived TR ordering before interpreting the comparison. Also report centered-logit error restricted to the answer and five competitors, squared gap error, a rank-matched random-subspace control, and a frequency-matched random-vocabulary control. The earlier spectral diagnostic G-0084 (a repeated centered-logit error direction) failed to beat its trace control at the targets, which gives the fidelity comparison a concrete purpose. [OBS:candidates/A.md] [OBS:knowledge/graveyard.jsonl]

**A — Inspect signed errors and transfer.** Decompose mean squared gap error into squared mean and variance, reporting how positions and competitor ranks were pooled. Separately, compare the top 64 principal directions of the pooled prose difference vectors with label-difference spans for banking77, clinic150 and TREC question classification. Principal angles require only token IDs and output weights. Where aligned decision-position errors exist, define captured share as \(\sum_i\|P_{64}v_i\|^2/\sum_i\|v_i\|^2\), where \(v_i\) is the decision error projected into the corresponding task-label span. Report an undefined share for a zero denominator. The isotropic rank-64 reference is \(64/4096\), about 1.6% for a 4,096-dimensional state. A projector containing the label span should recover 100% on a nonzero fixture. A small pooled overlap would limit this transfer argument while leaving a prefix-local effect possible. [OBS:candidates/A.md] [INFER]

## Conflicts

| Disagreement | Cheapest resolving action and cost |
|---|---|
| A identifies squared logit-gap error with energy in the competitor span. B measures orthogonal projection energy. For the matrix \(V\) of answer-minus-competitor rows and post-normalization head-input error \(e\), the respective quantities are \(\|Ve\|^2\) and \(\|V^\dagger V e\|^2\). [OBS:candidates/A.md] [OBS:candidates/B.md] | Double one row in a synthetic fixture. Its squared gap contribution quadruples while its span stays fixed. Use the orthogonal projector for the ledger’s stated subspace prediction and report gap energy separately. Compare both paired orderings on saved states to determine whether the distinction matters empirically. CPU only, 0 GPU-hours. [INFER] |
| A would reject the claim if six configurations rank similarly under projected energy and TR. B tests the knapsack–`s0le` pair against total hidden-state error. [OBS:candidates/A.md] [OBS:candidates/B.md] | Tabulate the paired total/projected orderings at each budget beside the available six-configuration rank correlations. Global concordance can coexist with a reversal for this particular pair. Apply the ledger falsifier to the full-sample pair and retain concordance as a redundancy diagnostic. CPU only if archived measurements exist, 0 additional GPU-hours. [OBS:knowledge/claims.jsonl] [INFER] |
| A proposes new forward passes and ranks the direct projection test first. B prioritizes an analysis of the running experiment’s outputs. [OBS:candidates/A.md] [OBS:candidates/B.md] | Inspect the E-0011 manifests and tensor shapes first, at 0 GPU-hours. Scalar energies suffice for some ordering checks but cannot reconstruct projections onto donor spans. A matched-subset replay was estimated in review at roughly 1 GPU-hour, without a timing record. It would require separate budgeting. [OBS:reviews/R2.md] [INFER] |

## Dropped

- **Duplicate full forward pass.** A’s proposed 13 passes, estimated at 4–6 GPU-hours, repeat the central comparison already assigned to E-0011. Neither the stated throughput nor retention of all six configurations is verified. Keep the controls that the archive can supply. [OBS:STATE.yaml] [OBS:candidates/A.md] [OBS:reviews/R2.md]
- **Invalid falsifiers and attributions.** Agreement with TR, failure to beat an isotropic null, or a mean-dominated gap error cannot individually refute the paired projection claim. A signed mean over changing prose tokens also cannot establish C-0024 (a constant preference offset for a fixed TREC label pair under fixed label maps). Leave that thread’s status unchanged. The explanation allowing every possible outcome was dropped because it discriminates none. [OBS:knowledge/claims.jsonl] [OBS:reviews/R1.md] [INFER]
- **Outcome-selected decision-token experiment.** A proposes predicting which allocation alone answers an item correctly from the first position where their outputs diverge. The historical in-context-learning panel had 38 knapsack-only successes versus five `s0le`-only successes at 5.762 GiB despite tied first-token performance. That motivates looking later, but selecting the position from observed divergence biases the comparison and gives concordant items no equivalent position. Reconsider only with an outcome-independent position rule and a fixture checking the perturbed *margin* against a known reference margin. The reused panel cannot validate a search metric. [OBS:candidates/A.md] [OBS:reviews/R1.md] [OBS:reviews/R2.md]
- **Metric promotion from pooled transfer.** Principal angles and captured share survive as descriptive checks. Neither high overlap nor a favorable historical ranking demonstrates that a metric selects better allocations prospectively. No earlier graveyard entry is revived, and neither review identified a fabricated citation. [OBS:reviews/R1.md] [OBS:reviews/R2.md] [INFER]

## Ranked shortlist

1. **Own versus matched-donor competitors.** Conditional on a full-sample reversal, this is the one new experiment that directly separates prefix-specific protection from protection shared across plausible competitor sets for the same answer. [INFER]
2. **Fidelity and geometric controls.** Attach these to the archived analysis wherever the inputs exist. They establish whether gap weighting, total error or generic rank-matched geometry reproduces the ordering, even if the proposed reversal fails. [INFER]
3. **Pooled prose-to-label overlap.** Retain as a descriptive CPU analysis when reference token IDs and label spans are available. The optional captured-share measurement needs aligned task errors. A proposed replay costing under 1 GPU-hour is outside the CPU analysis. [OBS:candidates/A.md] [INFER]

**Why the top proposal beats the others.** A matched donor retains the reference answer and plausible competitors while changing their relation to the current prefix. A random span removes both properties, and pooled label overlap changes the population and the geometry together. Only the donor contrast isolates the choice between the two explanations on the same observed errors. [INFER]

## Knowledge updates

No claim, status, reference or graveyard update is warranted. No external literature search was performed in this synthesis. The literature gap check is outstanding, and no novelty claim is made. The nearest internal comparison is E-0011, whose full-sample projection test is already running. [OBS:STATE.yaml] [INFER]

```concept
flowchart LR
  F["FP16 prose prefix"] --> C["Reference answer and five competitors"]
  F --> E["Paired head-input errors"]
  C --> O["Own competitor span"]
  C --> D["Matched donor span (changed)"]
  E --> M["Project the same errors"]
  O --> M
  D --> M
  M --> R["Compare own and donor advantages by document"]
```

~~~prereg
# Preregistration — Does the current prefix’s competitor set matter?

**In plain words.** A compression allocation might preserve distinctions among the particular next tokens competing at this position, or it might preserve directions shared across positions with the same likely answer. Score each measured error twice, once with its own competitors and once with competitors from another matched prefix. A larger advantage for the original set would distinguish these explanations on eligible prose prefixes. [INFER]

- Type: discriminative
- Target claims: C-0039 (larger total error but smaller competitor-span error for the knapsack allocation).
- Depends on: E-0011 (the full-sample prose projection experiment).
- Question: If the full-sample reversal holds at both budgets, is the knapsack’s projected-error advantage larger with the prefix’s own competitors?

## Machine-readable predictions

These thresholds encode the narrower prefix-specific prediction conditional on the original reversal. Failure to cross them does not independently falsify C-0039. [INFER]

```predictions
- claim: C-0039
  metric: own_minus_donor_5_155_gib
  group: knapsack_minus_s0le
  direction: below
  threshold: 0
  why: "A negative contrast means the current competitors give the knapsack a larger projected-error advantage at 5.155 GiB."
- claim: C-0039
  metric: own_minus_donor_5_762_gib
  group: knapsack_minus_s0le
  direction: below
  threshold: 0
  why: "A negative contrast means the current competitors give the knapsack a larger projected-error advantage at 5.762 GiB."
```

## Hypotheses under test & predictions

| Explanation | Expected measurement | Discriminating alternative |
|---|---|---|
| Protection depends on current competitors. | The full-sample reversal holds, and own-minus-donor is negative at both budgets. [SPEC] | A positive contrast favors the substituted competitors at that budget. [INFER] |
| Protection is shared across competitor sets for the same answer. | The reversal holds, the donor advantage persists, and the contrast is zero in expectation. [SPEC] | Intervals wholly below zero at both budgets resolve an additional own-prefix advantage. A zero-containing interval alone cannot establish equivalence. [INFER] |
| The original reversal is absent. | The audited full sample meets the original falsifier at either budget. [OBS:knowledge/claims.jsonl] | A reversal meeting the parent experiment’s criteria at both budgets permits the specificity comparison. [INFER] |

## Design

- **Manipulation and controls.** Hold prefix, document, reference answer, recipient error, numerical span rank and shared output head fixed. Change the five competitors as a set. Use all eligible same-document donor prefixes with the same reference top token and rank, excluding identical competitor sets. Compute numerical rank in float64 using the singular-value cutoff `max(V.shape) * eps64 * largest_singular_value` for all projectors. [INFER]
- **Inputs and smallest setup.** Use E-0011’s archived Qwen3-8B document and prefix identifiers, six reference token IDs, shared output weights, and paired post-final-normalization head-input states or recoverable errors. Use one archived run per allocation per budget, with the corresponding FP16 reference. Verify prefix alignment, head identity and tensor location before analysis. The exact post-normalization difference gives the linear gap change under a shared head. A Jacobian applied before normalization would give an approximation. [INFER]
- **Coverage.** Use the same complete recipients and paired documents across budgets. For each document report eligible/total prefixes, eligible answer-token counts and frequencies, donors per recipient and the count sharing zero through four competitors. Restrict inference to eligible prefixes. As a design choice, fewer than three common documents with at least one eligible recipient each makes the contrast unassessable. Report counts even then. [INFER]
- **Seeds.** The archived model runs are fixed. Use seeds 11, 23 and 47 for synthetic isotropic fixtures and three batches of 10,000 document-bootstrap replicates. Pool bootstrap draws. These seeds measure numerical sampling uncertainty and add no model runs. [INFER]
- **Known-answer checks.** FP16 against itself gives zero total, projected and residual energies. Isotropic perturbations give mean projected fraction \(r/d\) for rank \(r\) in dimension \(d\), within three Monte Carlo standard errors. An in-span perturbation gives fraction one. With an explicit donor map, identical projectors give zero specificity contrast even for unequal arm errors. With orthogonal rank-one spans, unit recipient errors along the swapped directions and a zero-error comparator give own energy zero, donor energy one and contrast minus one. Separately test eligibility with distinct competitor IDs spanning the same space and with identical competitor sets that must be excluded. [INFER]

## Metrics

For each arm let \(e=h_{\rm arm}-h_{\rm FP16}\) at the common output-head input. For the five answer-minus-competitor output-weight rows \(V\), use \(P=V^\dagger V\). Report \(\|e\|^2\), \(\|Pe\|^2\) and their orthogonal remainder in squared hidden-state units. Record \(\|Ve\|^2\) separately in squared logit units. [INFER]

For each budget compute knapsack minus `s0le` in total energy \(T\), own projected energy \(A\), and donor projected energy \(D\). The primary contrast is \(Q=A-D\). Average donors equally per recipient, recipients equally per document and documents equally. Keep the original full-sample result separate. For \(Q\), form simultaneous 95% intervals across both budgets using paired document resampling and two Bonferroni-adjusted percentile intervals (1.25th and 98.75th percentiles). Report \(A,D,T\) and coverage alongside them. A negative \(D\) **point estimate** is the descriptive criterion for a retained donor advantage. [INFER]

## Decision rule

Apply the first applicable row. The original full-sample result is judged using E-0011’s audited criteria. For each assessable budget classify the interval for \(Q\) as negative (upper bound below zero), positive (lower bound above zero), or unresolved (contains zero, including an endpoint). “Differs across budgets” means those interval classifications differ. [INFER]

| Priority and outcome | Interpretation | Claim and next stage |
|---|---|---|
| 1. The full sample meets the parent falsifier at either budget. | The original ordering fails irrespective of donor behavior. | At S8, the audited analysis stage, apply the parent falsifier to C-0039 and stop the conditional test. |
| 2. The parent is unavailable, unaudited, or establishes neither falsification nor the reversal at both budgets. | The prerequisite for interpreting specificity is unresolved. | Preserve the current claim status pending parent analysis at S8. |
| 3. The reversal holds, but inputs, fixtures, common-document coverage or interval calculation fail. | Specificity is unassessable. | Retain the parent verdict at S8 and record the precise missing input or failed check. |
| 4. Both intervals are negative. | Current competitors yield a larger relative advantage at both budgets, including when donors also retain an advantage. Report whether matched own energies themselves favor the knapsack. | Retain the parent verdict and record audited evidence for the narrower contrast at S8. |
| 5. Both intervals are unresolved and both donor point estimates are negative. | Some estimated advantage survives substitution at both budgets. Equality of effects remains unresolved. | Retain the parent verdict and leave specificity open at S3, the hypothesis-revision stage. |
| 6. Both intervals are unresolved and either donor point estimate is zero or positive. | Neither a consistent retained donor advantage nor an own-prefix advantage has been established. | Retain the parent verdict and leave specificity open at S3. |
| 7. Both intervals are positive. | Substitution favors the knapsack more at both budgets, opposing the narrower prediction. | Retain the parent verdict and revise the specificity explanation at S3. |
| 8. Interval classifications differ across budgets. | The two-budget specificity prediction lacks consistent support. Report the classification and estimates at each budget. | Retain the parent verdict and return the narrower explanation to S3. |

## Budget

- Max GPU-hours: 0 additional. Missing states trigger the unassessable outcome under this registration.
- Max wall-clock: 24 hours of CPU analysis after parent artifacts are available, chosen as an execution cap rather than a measured runtime.

## Pseudocode

```
read audited parent verdict and apply prerequisite decision rows
validate archived head, states, prefixes and reference token alignment
run projection, subtraction and eligibility fixtures
build own projectors and eligible donor maps
for each paired document, recipient, budget and allocation:
    score the recipient error on its own span
    score the identical error on each donor span and average donor scores
aggregate paired allocation differences by recipient and then by document
resample whole documents jointly across budgets
report full-sample verdict, matched estimates, intervals, coverage and decision
```
~~~

~~~brief
**What changed.** We identified a comparison that can explain why a compression allocation preserves likely answers if the running experiment confirms that it does.

**Question.** Does the knapsack allocation preserve the distinction between the next tokens competing at this particular position, or does its advantage carry over to other positions with the same likely answer?

**Result.** E-0011 (the running prose projection experiment) tests whether the knapsack has more total hidden-state error than the existing search pick but less error in answer-separating directions at both 5.155 and 5.762 GiB. The follow-up keeps each error fixed and substitutes competitors from another position in the same document with the same reference answer.

**Why we think so.** This is reasoning only. We do not know the outcome or whether the necessary states were saved. No literature search was performed, and the literature gap check is outstanding.

**What would prove it wrong.** A worse projected-error ordering at either budget would falsify the original prediction. A reliably larger advantage with substituted competitors would count against the narrower explanation.

**Disagreements.** The models differed over repeating the measurement and over orthogonal projection energy versus squared logit-gap error. We chose orthogonal projection for C-0039 (error energy in the spanned subspace) because it measures the quantity named in the claim. Gap error remains a control.

**Next.** Inspect the saved artifacts. If the reversal holds and paired states are recoverable, run the matched comparison on CPUs at zero additional GPU-hours.
~~~