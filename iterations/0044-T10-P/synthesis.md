I'm finalizing the gate response now: answering the reviewer's five issues, then writing the revised proposal and prereg for the prose test of C-0039.

# T10, iteration 44 (Stage P, final after gate): corrected prose test of C-0039

**Summary.** C-0039 says the knapsack's quantization error, although larger overall, avoids the hidden-state directions that separate each position's likely next tokens. E-0018 could not test it because no prose hidden states were archived. I accept the review's main points. The decision rule is rebuilt so the parent can be promoted only when projected error is lower and total error is higher for the knapsack at both target budgets. The capture is aligned to the existing J evaluator's shifted positions at 4,096 tokens. Instead of killing C-0057, C-0058 and C-0059, I park them, because no experiment has tested them. A top-one decision readout is added. The prior that C-0039 survives is still low, about 15%. The cost is about 5 GPU-hours.

## Analysis

**Gate responses**
- **I1 (accept, fatal).** The draft's rows could promote C-0039 without a higher knapsack total error. They also named an already-subtracted contrast as a group and then applied `vs`. The final uses named paired-contrast bounds with no `vs`. Win requires the upper bound of projected error below 0 and the lower bound of total error above 0, at both 5.155 and 5.762 GiB. A resolved opposite ordering at either target kills the parent. Anything else is HOLD. Fixtures test all three outcomes and a failed sanity check.
- **I2 (accept, fatal).** I could not verify the J evaluator's masking myself, so I adopt the reviewer's description as an input to check. The run uses the J evaluator unchanged: 4,096-token inputs and 128-token cache chunks. It captures head inputs at the shifted-loss-mask positions, including the final prefill state. Document IDs and token hashes are frozen before running. One document and one arm check that signed gaps rebuilt from captured states match the evaluated logits within tolerance. The test is described as a 4,096-token prose screen.
- **I3 (accept, major).** Squared gap energy cannot separate widening a lead from crossing a boundary. C-0071 sign agreement is reported descriptively. C-0072 is reported only where a projected reversal is resolved. The same logits give full-vocabulary top-one changes and the share of replacement winners outside the reference top six. BiLD is cited as precedent for position-specific competitor gaps.
- **I4 (accept, major).** The infeasible donor design and the leader-identification problem show those hypotheses are untestable as designed, not false. I park C-0057, C-0058 and C-0059 with the design requirements in their notes. If the parent survives, the own-versus-borrowed contrast gets first priority.
- **I5 (accept, major).** The 4.548 GiB sign (paired interval −2.62 to +0.04) is descriptive. The 5.357 GiB loss is a separate check. Per-task scores and output types are shown by budget. Before any selector trial, the retrospective upper bound inside the permitted pool is computed. Any selector then needs locked picks and fresh comparisons against knapsack and grid.

**Remaining constraint.** The directive against variants applies: the parent test is the only new experiment. The reviewer's rank is C-0039, C-0071, C-0072.

## Open questions
- Does a resolved projected reversal at a target also change full-vocabulary top-one winners? We don't know yet. The same pass measures it.
- Does the permitted pool contain a selection that beats the knapsack? E-0013 is expected to answer this.

## Ranked shortlist
1. The prose test of C-0039 with C-0071 and C-0072 as controls (about 5 GPU-hours).
2. The own-versus-borrowed contrast for C-0057, only if the parent survives (0 GPU-hours on stored states).

## Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0071","kind":"hypothesis","title":"Competitor projection merely tracks total error","statement":"On Qwen3-8B 4,096-token gov_report prose, the knapsack-minus-s0le difference in hidden-state error energy projected onto each position's own five answer-minus-competitor unembedding directions has the same sign as the difference in total hidden-state error energy at each of 4.548, 5.155, 5.357 and 5.762 GiB, so the projection carries no ranking information beyond total error.","status":"hypothesized","evidence":[],"parents":["C-0039"],"predictions":["Projected and total energy knapsack-minus-s0le point estimates share sign at all four budgets on held-out documents."],"falsified_by":"At any budget the paired document-bootstrap 95% intervals for projected and total differences both exclude zero with opposite signs.","source":"A"}
{"op":"add","id":"C-0072","kind":"hypothesis","title":"Energy orderings disagree across spaces","statement":"At a budget where the projected hidden-state energy difference (knapsack minus s0le) on Qwen3-8B prose is resolved below zero, the logit-scale competitor energy difference is non-negative, because the orthogonal projector discards unembedding-difference norms.","status":"hypothesized","evidence":[],"parents":["C-0039"],"predictions":["At a budget with a resolved projected reversal, the logit-scale competitor energy difference is above zero."],"falsified_by":"At every budget with a resolved projected reversal, projected and logit-scale differences have the same sign.","source":"A"}
{"op":"update","id":"C-0039","status":"hypothesized","notes":"Iteration 44 (P): E-0018 was infeasible (no prose states archived). Replaced by one corrected prose test against J and total error, aligned to the J evaluator's shifted positions, with promotion requiring lower projected and higher total error for the knapsack at both targets. Prior low (about 15%) because archived prose top-two gap error (C-0065) and total centred-logit error (C-0002) favour s0le."}
{"op":"update","id":"C-0057","status":"parked","notes":"Parked iteration 44: E-0018 ran zero jobs (archived states are synthetic, one scored position per prompt order). Revisit only if the parent prose effect is established at both budgets; then compare each prefix's own span with same-document, same-leader donor spans on identical recipient positions, matching donor rank and reporting span overlap and recipient coverage."}
{"op":"update","id":"C-0058","status":"parked","notes":"Parked iteration 44: changing the leader inside the same six-token set preserves the span of output-weight differences, so a later test needs changed-leader donors on identical recipients with matched rank, token overlap and projector overlap, and an equivalence tolerance fixed before scoring."}
{"op":"update","id":"C-0059","status":"parked","notes":"Parked iteration 44: if the parent survives, reuse the changed-leader recipients and add one fixed rank-matched span defined from reference prose before scoring either compressed arm."}
{"op":"update","id":"C-0060","status":"parked","notes":"Parked iteration 44: conditional on an unmeasured prose projected-energy reversal; testable at zero GPU on the stored states if C-0039 survives."}
{"op":"update","id":"C-0061","status":"parked","notes":"Parked iteration 44: its prediction (all document intervals contain zero) is a by-product of the parent test."}
{"op":"update","id":"C-0062","status":"parked","notes":"Parked iteration 44: conditional on a knapsack total-error excess on prose, which the parent test measures."}
{"op":"update","id":"C-0063","status":"parked","notes":"Parked iteration 44: the position profile of total error is computable from the stored states if the parent survives."}
```

```refs-jsonl
{"id":"arXiv:2406.13555","title":"BiLD: Bi-directional Logits Difference Loss for Large Language Model Distillation"}
{"id":"doi:10.18653/v1/2025.findings-emnlp.515","title":"FIER: Fine-Grained and Efficient KV Cache Retrieval for Long-context LLM Inference"}
```

```searches-jsonl
{"query":"LLM quantization top k logits logit ranking preservation pairwise logit differences","where":"web","purpose":"prior art for competitor-gap objectives (C-0039)","found":[{"id":"arXiv:2406.13555","title":"BiLD: Bi-directional Logits Difference Loss for Large Language Model Distillation","relevance":"partial","note":"Position-specific top-k pairwise logit differences in a distillation loss."},{"id":"doi:10.18653/v1/2025.findings-emnlp.515","title":"FIER: Fine-Grained and Efficient KV Cache Retrieval for Long-context LLM Inference","relevance":"partial","note":"Margin-based objective preserving top-k attention ranking under key quantization."}],"conclusion":"Competitor-gap and ranking ingredients have prior art; no published equivalent of orthogonal hidden-state projection scoring intact mixed-precision allocations was established."}
```

```matrix-csv
arXiv:2406.13555,"BiLD: Bi-directional Logits Difference Loss for Large Language Model Distillation","LLM distillation","top-k logit differences carry teacher knowledge","pairwise top-k logit-difference loss","method paper","not about quantization allocation","precedent for position-specific competitor gaps"
doi:10.18653/v1/2025.findings-emnlp.515,"FIER: Fine-Grained and Efficient KV Cache Retrieval for Long-context LLM Inference","KV cache retrieval","top-k ranking matters under key quantization","margin-based quantization objective","method paper","attention ranking, not output decisions","precedent for margin-preserving quantization"
```

```concept
flowchart LR
  D[Disjoint gov_report docs, 4096 tokens] --> F[FP16 Qwen3-8B]
  D --> K[knapsack]
  D --> S[s0le]
  F --> E["error e at J-mask positions"]
  K --> E
  S --> E
  F --> V["own top-5 competitor directions (changed: per position)"]
  E --> A["A projected"]
  E --> T["T total"]
  E --> L["L logit-scale"]
  E --> W["top-1 winner change"]
```

~~~prereg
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
~~~

```response
- id: I1
  issue: "Prediction rows could promote C-0039 without higher knapsack total error, and misused vs on an already-subtracted contrast."
  decision: accept
  reason: "Rows now use named paired-contrast bounds without vs; promotion needs projected upper bound below 0 and total lower bound above 0 at both targets, with fixtures for all outcomes."
- id: I2
  issue: "The last-512 hidden-state slice is offset from the J evaluator's shifted positions at 4,096 tokens."
  decision: accept
  reason: "The probe wraps the J evaluator, captures at its shifted-mask positions including the final prefill state, and a one-document gap-reconstruction check gates the run."
- id: I3
  issue: "Squared gap energy cannot separate widening from crossing, and same-sign estimates do not show equivalence."
  decision: accept
  reason: "C-0071 and C-0072 become descriptive controls; a top-one change and outside-top-six readout is added, and BiLD is cited as precedent."
- id: I4
  issue: "Killing C-0057 to C-0059 is unsupported; the failed inventory shows infeasibility, not falsity."
  decision: accept
  reason: "They are parked with design requirements, and the own-versus-borrowed contrast gets first priority if the parent survives."
- id: I5
  issue: "The 4.548 GiB sign was a hard gate and a two-arm screen was treated as enough to trigger selection."
  decision: accept
  reason: "4.548 is descriptive, 5.357 is a separate check, and a permitted-pool upper bound plus locked picks against both baselines are required before any selector trial."
```

~~~brief
**What changed.** The follow-up ideas about where the knapsack's protection comes from are parked, and the parent idea gets one corrected prose test.
**Question.** Does error along the directions that separate a position's likely next tokens favour the knapsack at 5.155 and 5.762 GiB (gibibytes), where the J-search pick looks better under the existing divergence score?
**Result.** One run of about 5 GPU-hours stores hidden states of the 16-bit model, the knapsack and the J-search pick on 4,096-token prose, aligned exactly to the existing evaluator's positions. The idea is promoted only if the knapsack has lower subspace error and higher total error at both budgets. A same-pass readout shows whether top-one next-token choices change.
**Why we think so.** Reasoning only. Archived prose evidence leans against it: the top-two gap error is larger for the knapsack at both budgets.
**What would prove it wrong.** The subspace error being resolved higher for the knapsack at either target budget.
**Disagreements.** None remaining; all five review points were accepted.
**Next.** Queue the run, then analyze. If it survives, test the parked own-versus-borrowed contrast at no GPU cost.
~~~

~~~research-md
# Mixed-precision search for long-context models — research overview
## Problem
We seek a benchmark-free way to choose weight precision, key/value cache precision and pruning under a memory budget, beating both a knapsack search and a grid. On Qwen3-8B, the knapsack beat `s0le` (the pick of a search minimizing prose divergence from 16-bit, called J) by 0.87 eight-family macro points at 5.155 gibibytes (GiB) (paired 95% interval +0.11 to +1.60) and by 1.06 at 5.762 GiB (+0.38 to +1.75). It lost by 1.31 at 4.548 GiB (interval −2.62 to +0.04) and by 0.74 at 5.357 GiB. Fidelity-to-16-bit readings tried so far rank the knapsack behind at the two target budgets.
## What is established
- Shuffle agreement as a metric (C-0042) is refuted by audited synthetic probes E-0012 and E-0015.
- On synthetic prompts, E-0011 found decision-subspace error did not show the predicted pattern at either target, and the knapsack had lower total error (C-0064).
- Perfect retrospective selection among five archived configurations still falls short of the knapsack (C-0003).
## Current hypotheses
- C-0039 (knapsack error avoids answer-separating directions on prose): reasoning only, prior low. A corrected 5-GPU-hour prose test is queued, with C-0071 (projection just tracks total error) and C-0072 (hidden-space and logit-space orderings disagree) as controls.
- C-0046 (knapsack sits in the far tail of a uniform sample): E-0013 running.
- C-0041 (compression corrects 16-bit errors): tested by the queued E-0014.
## Tried and dropped
- Reweighted divergence, margin and spectral selectors, total centred-logit error (failed its no-harm gate), synthetic retrieval selectors, shuffle agreement.
- Parked, not killed: C-0057 to C-0063 (follow-ups of C-0039), because their premise is unmeasured and the archived donor design was infeasible.
## Open questions and next step
Does any permitted configuration beat the knapsack (E-0013)? Does subspace error rank correctly on prose? We don't know yet; the prose run decides.
~~~

## Vote

The prose test is the cheapest decisive measurement for this thread. It kills or promotes the parent from one run, and the stored states make the parked follow-ups free to test.

```vote
next: A
focus: [C-0039, C-0071, C-0072]
reason: "Run the corrected 5-GPU-hour prose test of whether error along each position's own decision directions favours the knapsack where J does not, and analyze it; follow-up ideas C-0057 to C-0063 stay parked until it is decided."
est_cost_gpu_h: 5
unresolved_fatal: []
kill: []
park: [C-0057, C-0058, C-0059, C-0060, C-0061, C-0062, C-0063]
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: normal
escalate: false
escalate_reason: ""
```