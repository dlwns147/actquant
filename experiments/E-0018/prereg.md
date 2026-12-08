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
