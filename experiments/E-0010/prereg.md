# Preregistration — Historical panel portability and memory eligibility

**In plain words.** Re-score identical archived answers under two weighting schemes and independently reconstruct the memory used by each comparator. The two measurements distinguish a change in benchmark composition from a change in which configurations qualify for comparison. [INFER]

- Type: diagnostic
- Target claims: C-0036 (historical panel portability), C-0037 (memory accounting changes the comparison).
- Depends on: none
- Question: Do the two target-budget comparisons survive reweighting and an independent eligibility check?

## Machine-readable predictions

```predictions
- claim: C-0036
  metric: target_budgets_with_paired_95pct_panel_difference_interval_covering_zero
  group: historical_six_minus_eight
  direction: above
  threshold: 1
  why: "The jointly resampled interval for the six-task minus eight-family contrast difference is predicted to include zero at both 5.155 and 5.762 GiB."
- claim: C-0037
  metric: configurations_exceeding_half_percent_with_eligibility_loss_or_order_reversal
  group: target_budget_archive
  direction: above
  threshold: 0
  why: "The accounting prediction requires at least one discrepancy above 0.5% of its budget that makes a configuration infeasible or reverses the arm memory ordering."
```

## Hypotheses under test and predictions

| Hypothesis | Predicted observation | Competing observation |
|---|---|---|
| Historical panel portability | The paired difference interval covers zero at both targets, and the signs can be inspected directly. | A target flips sign with a resolved difference between panels. |
| Memory miscounting | A qualifying discrepancy changes feasibility or ordering. | Every comparator agrees within tolerance and retains eligibility and ordering. |

## Design

- Manipulated variables: Change the panel weights on the same answers and independently reconstruct the bytes used by the same configurations.
- Controls and baseline: Reproduce the official eight-family scorer. Use all ten archived budgets, identical items and the intact knapsack and `s0le` arms. For the six-task macro, equally weight `json_kv`, `kilt_nq`, `kilt_triviaqa`, `kilt_hotpotqa`, `banking77` and `clinic150`. No fresh verdict items are consumed. [OBS:process/directives.md]
- Pairing and seeds: Use one deterministic archive read, with no model seeds. Bootstrap unique question clusters within task, preserving repeats and using each draw jointly across arms, panels and budgets. Record three fixed resampling seeds as numerical stability checks, never as independent model runs. [INFER]
- Memory: For every archived comparator at both targets, count packed weight codes, scales, zero points, key/value cache codes and metadata at 16K context, and pruning masks. Include padding and count shared storage once under a common definition. Compare integer bytes with the original integer budget before rounding to GiB. [INFER]
- Known answers: The historical knapsack-minus-`s0le` contrasts must reproduce −1.31, +0.87, −0.74 and +1.06 macro-score points at 4.548, 5.155, 5.357 and 5.762 GiB respectively, at published precision. On the matching TREC coarse archive slice, check the reported knapsack and FP16 accuracies of 0.789 and 0.680. Identical weights must produce a zero panel difference in every paired replicate. Hand-count an odd number of packed 4-bit codes, a partial quantization group and a padded mask. The fixture must qualify at its byte count and fail one byte below it. [OBS:CHARTER.md] [OBS:candidates/A.md] [OBS:candidates/B.md]

## Metrics

Primary metrics are the two registered quantities above. Report each target’s two contrasts, their difference in macro-score points, its paired 95% interval, integer-byte discrepancies, eligibility, memory ordering and error direction. The **ten-budget count of matching contrast signs is descriptive only**. Report per-task contributions under both weightings, including the signed `json_kv` contribution and the remaining contrast after subtracting it. [INFER]

Inventory FP16 outputs before reporting exclusive-win counts, fractions and contributions to T09. Report missing coverage and zero denominators explicitly. For the stop diagnostic, validate against planted examples of both a greedy stop and a length cutoff after a correct partial answer. Require an actual stop record, report stop-position logits where available, and compare the upper bound of the net paired contribution with the observed exact-match deficit. Missing stop evidence leaves that diagnostic unresolved. [INFER]

## Decision rule

| Outcome | Interpretation and next stage after audit |
|---|---|
| Both targets preserve sign and both panel-difference intervals cover zero. | Record historical target sign preservation. Interval coverage alone does not establish equivalence. Retain fresh-item evaluation as a separate prospective test. |
| Either target flips sign and its panel-difference interval excludes zero. | Record the registered falsifier of target portability and revisit the historical interpretation in analysis. |
| A flip is uncertain, the sign is zero, or magnitude changes with sign preserved. | Report sign and magnitude separately. A non-target mismatch alone does not trigger the target falsifier. |
| A discrepancy exceeds 0.5% of budget and changes eligibility or reverses ordering. | Record the accounting finding and its direction. Withdraw an equal-budget win if the winning knapsack is infeasible. A reversal with both arms feasible establishes the accounting change only. An error favoring `s0le` leaves inflation of the knapsack advantage unresolved. |
| Every discrepancy is within 0.5% at both targets and eligibility and ordering are unchanged. | Record the C-0037 falsifier after audit. Partial criteria or missing manifests leave the effect unresolved. |
| An auxiliary analysis lacks coverage or fails its fixture. | Mark that analysis inconclusive. Keep C-0045 parked. Revisit a retrieval study only if the target decomposition gives it a score contribution to explain and the prior revival conditions are verified. |

## Budget

- Max GPU-hours: 0.
- Max wall-clock: 4 hours as a planning limit. The decomposition estimate is 1–2 CPU-hours; archive access and recount time are unmeasured. [INFER]

## Pseudocode

```
verify published scores, stop fixtures and one-byte boundary
score both panels on identical archived answers at ten budgets
resample question clusters jointly and report paired panel differences
count target intervals containing zero; report sign counts separately
recount target manifests and compare exact bytes, eligibility and direction
export covered item diagnostics and mark missing evidence
```
