# Preregistration — Does decision-subspace error rank the knapsack correctly on 4,096-token prose?

**In plain words.** We store the compressed and 16-bit models' final hidden states on prose at exactly the positions the J evaluator scores. We then ask whether error along each position's own competitor directions favours the knapsack where J does not, while total error does not. The knapsack is used only as an unchanged comparator.

- Type: discriminative test of a metric against measured rivals
- Target claims: C-0039 (decision-subspace protection), C-0071 (projection tracks total error), C-0072 (energy orderings disagree)
- Code change: new probe under `tests/rloop/` that wraps the existing J evaluator and captures head inputs at its shifted-loss-mask positions, including the final prefill state.
- Depends on: none

## Hypotheses under test & predictions
Contrasts are knapsack minus `s0le`, paired over documents. A = projected energy, T = total energy, L = logit-scale competitor energy (all per position, then per document).

| Hypothesis | A at 5.155 / 5.762 | T at 5.155 / 5.762 | L |
|---|---|---|---|
| C-0039 | upper bound < 0 at both | lower bound > 0 at both | any |
| C-0071 | same sign as T | same sign as T | same |
| C-0072 | resolved < 0 at a budget | — | ≥ 0 there |

Historical benchmark signs (8-family macro, knapsack minus `s0le`): 4.548 GiB −1.31 (paired 95% interval −2.62 to +0.04, descriptive only); 5.155 +0.87; 5.357 −0.74 (separate no-harm check); 5.762 +1.06.

```predictions
- claim: C-0039
  metric: proj_diff_ci_upper_5_155_gib
  group: knapsack_minus_s0le
  role: win
  direction: below
  threshold: 0
  why: "Projected-error upper bound below zero at 5.155 GiB, where the knapsack wins the verdict."
- claim: C-0039
  metric: proj_diff_ci_upper_5_762_gib
  group: knapsack_minus_s0le
  role: win
  direction: below
  threshold: 0
  why: "Same at 5.762 GiB."
- claim: C-0039
  metric: total_diff_ci_lower_5_155_gib
  group: knapsack_minus_s0le
  role: win
  direction: above
  threshold: 0
  why: "Total error must be resolved higher for the knapsack, otherwise the projection adds nothing over total error."
- claim: C-0039
  metric: total_diff_ci_lower_5_762_gib
  group: knapsack_minus_s0le
  role: win
  direction: above
  threshold: 0
  why: "Same at 5.762 GiB."
- claim: C-0039
  metric: proj_diff_ci_lower_5_155_gib
  group: knapsack_minus_s0le
  role: kill
  direction: above
  threshold: 0
  why: "Projected error resolved higher for the knapsack at 5.155 GiB is the opposite ordering and kills the parent."
- claim: C-0039
  metric: proj_diff_ci_lower_5_762_gib
  group: knapsack_minus_s0le
  role: kill
  direction: above
  threshold: 0
  why: "Same at 5.762 GiB."
```

## Design
- **Arms:** FP16, plus archived knapsack and `s0le` at 4.548, 5.155, 5.357, 5.762 GiB (9 passes). Everything else (AWQ recipe, calibration draw, KV quantization, ThinK pruning) is as archived.
- **Items:** 16 gov_report documents disjoint from J's 16 selection documents (primary) and J's selection documents (secondary). Document IDs and token hashes are frozen and logged before any run.
- **Positions:** the J evaluator's own shifted-loss-mask positions at 4,096 tokens with 128-token cache chunks, including the final prefill state.
- **Saved:** post-final-norm states (float16), FP16 top-6 ids, document and position ids, output-weight rows.
- **Metrics:** e = h_arm − h_FP16; V = rows w_top1 − w_k for k = 2..6; P = V†V in float64; A = ‖Pe‖²; T = ‖e‖²; L = ‖Ve‖²; J recomputed. Decision readout from the same logits: paired full-vocabulary top-one change rate and the share of replacement winners outside the reference top six. TR is reported as a control.
- **Sizing:** the decision is kill versus keep C-0039; the smallest effect that matters is a resolved sign. Noise is document sampling only (fixed models); no seeds beyond the bootstrap (seed 11, 10,000 replicates, whole documents resampled jointly). If 16 documents cannot resolve, the outcome is HOLD.
- **Reporting:** archived scores, output types and token/logit diagnostics by task and budget; the 4.548 sign is descriptive; the 5.357 loss is a separate check. Compute the permitted-pool retrospective upper bound before any selector proposal.

## Strongest simple baselines
- J (selected `s0le`; wrong at both targets) and T (total error). Both come from the same pass, so compute is matched.

## Known-answer sanity tests (all must pass before results are read)
1. FP16 against itself gives A = T = L = 0.
2. Isotropic Gaussian e in 4,096 dimensions gives mean A/T within 3 Monte Carlo standard errors of 5/d (seeds 11, 23, 47); e inside the span gives A/T = 1.
3. On one document with the reference and one compressed arm, positions match the J evaluator exactly and signed gaps rebuilt from captured states match the evaluated logits within a fixed tolerance.
4. Recomputed J for both arms at 5.155 GiB on the selection documents is within 2% of the archived J.
5. Decision-table fixtures give PROMOTE, KILL and HOLD on synthetic inputs, and a failed sanity check gives inconclusive.

## Primary diagnostic metric
Knapsack-minus-`s0le` difference in A, with the matching difference in T, at 5.155 and 5.762 GiB.

## Decision rule (first matching row)
| Outcome | Interpretation | Claim status change | Next |
|---|---|---|---|
| Any sanity test fails | Pipeline untrusted | none | D, redesign |
| A interval resolved above 0 at either target | Opposite ordering | C-0039 refuted; C-0071 supported if A and T signs agree at all four budgets | A, then STOP |
| A upper bound < 0 and T lower bound > 0 at both targets | Projection separates what total error does not | C-0039 supported on the fixed-pair screen only; C-0072 assessed per budget | A, then P: permitted-pool upper bound, then own-versus-borrowed contrast (C-0057) |
| A upper bound < 0 at both but T not resolved higher | Projection may just track total error | HOLD; C-0071 noted | A |
| Otherwise (intervals overlap zero) | Unresolved at this size | HOLD | A: consider 32 documents (about 2.5 GPU-hours) |

## Budget
About 5 GPU-hours on L40S; hard cap 8. CPU analysis under 2 hours. Storage about 0.6 GB per set.

## Pseudocode
```
freeze doc ids + token hashes
smoke: one doc, FP16 + one arm -> position alignment, gap reconstruction, J vs archive
for arm in FP16 + {knap, s0le} x 4 budgets:
    load as J pipeline; run J evaluator; capture head inputs at shifted-mask positions
per position: e, V, P (float64), A, T, L, TR, top-1 winner, outside-top-6 flag
aggregate positions -> docs -> paired bootstrap (10k, seed 11)
run fixtures; write metrics.json with predictions keys; apply decision table
```
