# T02 synthesis, iteration 6 (Stage S1, diagnose): does the knapsack rank TREC coarse questions better than FP16?

## Summary

This thread owns C-0025, the hypothesis that the knapsack's compression allocation ranks TREC coarse questions within each pair of classes better than the unquantized 16-bit floating-point model (FP16) does. The motivating observation is C-0008: on the 175 archived TREC coarse questions, the knapsack scores 0.789 accuracy at both 5.155 and 5.762 GiB, against 0.680 for FP16. That gap is about 19 questions. Both candidates propose the same core measurement. They score all six terminated class labels with teacher forcing on those 175 questions under the four label maps of R17 (the earlier answer-name renaming experiment), then compare the pairwise log-odds AUROC (area under the receiver operating characteristic curve) of the knapsack against FP16.

This merged design adopts the following, and makes each rule self-contained:
- From candidate A: three aligned FP16 reference passes for a noise floor, κ_q (the question-dependent shift ratio), the prose-search pick as an extra comparator, and sharing the run with T01 (the constant-offset thread).
- From candidate B: corrected and spoiled comparison counts, equal weighting of class pairs, resampling within gold class, a hand-checkable AUROC fixture, and a frozen precedence rule for when the "positive" and "equivalent" outcomes overlap.

The design separates C-0025 from its rivals with high confidence. It cannot predict which hypothesis wins. All of it is labelled diagnosis on verdict items, because TREC coarse has zero fresh question clusters. Nothing here feeds calibration, metric design or selection.

This version also fixes every issue the faithfulness checker raised against the previous synthesis:
- Cancellation is now a subcase of practical equivalence.
- There is one reversal test throughout.
- The archive check covers three things separately.
- κ_q has a defined denominator, noise floor and nonlinear fixture.
- The held-out offset test is fully specified.
- Per-pair, per-map reporting is restored.
- The brief is narrower.
- Reviewer attribution is corrected.
- Candidate A's Banking77 and Clinic150 follow-up is restored.

## Definitions used throughout (frozen)

- **Arms.** All arms are intact comparators, never modified:
  - FP16;
  - the unchanged knapsack configurations at 5.155 and 5.762 GiB;
  - s0le, the prose-search pick. s0le is a second compression configuration chosen by our earlier J search (J = token-averaged divergence from FP16 on prose). Its generated TREC coarse accuracy matched FP16's 0.680 at 5.762 GiB.

  Every arm runs on L40S, the same hardware as C-0008 and R17, so the contrast stays on one hardware type.
- **Label score.** For question q, map m and class c, the label score is the sum of teacher-forced token log-probabilities of the complete mapped label name plus its prescribed terminator. This is called the terminated log-likelihood.
- **Pair log-odds.** For each of the 15 class pairs (a, b), ℓ_q = score(a) − score(b).
- **Pairwise AUROC.** For pair (a, b) and map m, the AUROC is the fraction of (question from a, question from b) comparisons in which the a-question has the larger ℓ_q. Ties count one-half.
  - **Primary average:** equal weight over the 15 pairs and the 4 maps.
  - **Secondary average:** each pair weighted by its number of cross-class comparisons, n_a·n_b, not by its question count.

  The contrast is arm minus FP16 pass 1.
- **Corrected and spoiled fractions.** These are the share of cross-class comparisons that move from wrong to right (corrected) or from right to wrong (spoiled), with half credit for transitions to or from a tie. The net AUROC change equals corrected minus spoiled. The **reversal fraction** R is corrected plus spoiled.
- **The single reversal test.**
  - R_noise is the largest reversal fraction among the three pairs of FP16 reference passes.
  - Reversals exceed noise if the 95% lower bound of ΔR = R(arm vs FP16 pass 1) − R_noise is greater than 0.02.
  - This one combined test is used in the body, the hypothesis table, the ledger notes and the preregistration.
- **κ_q (question-dependent shift ratio).** It is computed separately for each pair (a, b) and map m:
  - The change for question q is d_q = ℓ_q(arm) − ℓ_q(FP16 pass 1), over questions whose gold label is a or b.
  - The pair offset c is the mean of d_q.
  - V_res is the mean of (d_q − c)².
  - V_ref is the variance of ℓ_q under FP16 pass 1 over the same questions.
  - κ_q = Σ V_res / Σ V_ref, pooled with equal weight over pairs and maps.

  V_ref is the spread of the reference scores, so the ratio does not become zero over zero under a pure offset. Reviewer R1 proposed using the reference-score variance this way, and this synthesis adopted it. Reviewer R2 asked only for a defined denominator and a rule for exactly constant shifts.

  The noise floor κ_noise is the largest κ_q computed between pairs of FP16 reference passes. The thresholds apply to κ_q − κ_noise:
  - "> 0.10 above noise" means the 95% lower bound of κ_q − κ_noise exceeds 0.10;
  - "≤ 0.10" means its 95% upper bound is at most 0.10.

  On this scale, 0.10 means that the question-dependent part of the change has 10% of FP16's own log-odds variance.
- **Held-out residual accuracy gap.** This is the C-0024 test, owned by T01; T02 computes and shares it.
  - For each arm, budget and map separately, fit 6 additive per-class offsets on the label scores, with one class fixed at 0. The fit maximizes the gold-label log-likelihood of a softmax over the six offset-corrected scores, using training folds only.
  - Folds come from 5-fold splitting by query cluster. The clusters are the normalized-query clusters built by E-0001, the earlier archive analysis that deduplicated verdict items.
  - Held-out accuracy is the argmax over the six corrected scores.
  - The residual gap is held-out corrected knapsack accuracy minus held-out corrected FP16 (pass 1) accuracy, averaged over the four maps.
  - The gap is closed if its 90% interval lies within ±0.02.
- **Intervals.** Intervals come from 10,000 bootstrap resamples. Each resample draws query clusters within gold class and carries every arm, budget, map and pass for each sampled question before rebuilding all comparisons. One clustering is shared, following the E-0001 fix. Resampling question pairs would count one question many times, so it is not done.
- **"Same direction at 5.155 and under renaming".**
  - The all-map mean ΔAUROC at 5.155 has a point estimate above 0.
  - The mean over the three renamed maps at 5.762 also has a point estimate above 0.
  - Per-map estimates are reported but not individually required.

## 1. Convergent (both candidates)

- **The measurement.**
  - The right instrument is teacher-forced scoring of all six terminated labels on the 175 archived TREC coarse questions × 4 R17 maps, with the knapsack-minus-FP16 pairwise log-odds AUROC as the primary contrast.
  - A constant per-pair offset leaves AUROC unchanged by construction, so this contrast separates C-0025 from C-0024, the constant class-preference offset hypothesis. [INFER]
- **Arms and budgets.** The primary budget is 5.762 GiB, with direction also checked at 5.155 GiB. Both candidates use the intact knapsack only, with no hybrids or matched configurations. [OBS:knowledge/claims.jsonl]
- **Archive first.**
  - Check whether stored R17 outputs under `save/rename` already contain what is needed before spending GPU time.
  - Candidate A expects they hold only old-versus-new name odds; that is unverified. [SPEC]
- **Greedy-versus-constrained agreement gate.** The ledger's 95% agreement between the greedy generated label and the argmax over terminated labels is required before the score result is used to explain generated accuracy. [OBS:knowledge/claims.jsonl]
- **Nearest previous attempt.**
  - R17 measured generated labels and old-versus-new name odds, not full six-class scores. [OBS:context/PROJECT_recent.md]
  - No earlier work measured within-pair ordering.
- **Scope of conclusions.** Conclusions are a labelled diagnosis on verdict items only. TREC coarse has zero fresh clusters. [OBS:process/directives.md]

## 2. Divergent (survived review)

**From candidate A**
- **Repeated FP16 scoring for a noise floor.** Both reviewers want it kept. R1 warns that a deterministic rerun can give a floor of exactly zero. The merged design therefore makes the passes differ:
  - pass 1 is the standard run;
  - pass 2 is on the same node with a different batch composition and prefix-cache setting;
  - pass 3 is on a different L40S node.

  Bitwise-identical passes are reported as such. [INFER]
- **κ_q, to separate C-0024 from C-0026** (the order-preserving question-dependent shift hypothesis). It costs nothing extra once scores exist, and it is now fully defined above. [INFER]
- **s0le as a second comparator.** It is kept as an arm, but not as a known-answer control (see Dropped).
- **Run shared with T01.** The six-class scores are produced once and shared, and T01 makes the C-0024 decision.
- **Why the result matters to the main thread.** A supported C-0025 would show that the TREC coarse gain is a departure from FP16 that no fidelity-to-FP16 metric can reward. That bears on the main thread's metric work. [INFER]
- **Proposal 2: replication on 500 TREC train-split questions (P-main).** These questions are disjoint from the demonstrations and the verdict questions. The run tests generality only: the ledger registers P-main as replication-only, so it cannot overturn a verdict-item result. It is conditional on a nonzero primary result. Estimated cost is about 8 GPU-hours, budgeted at 12. [OBS:knowledge/claims.jsonl]
- **Proposal 3: resampling the 16K demonstration context** with three new class-balanced draws. Following R2, it is restated as a test of whether the sign and size of the AUROC change are sensitive across those three draws. Sign stability across three draws cannot by itself establish a property of the model, because a context interaction can change the size of the effect while keeping its sign. It is conditional, and costs about 2 GPU-hours, budgeted at 3. [INFER]
- **Parking lot (restored).** If C-0025 is supported, test whether the same within-pair AUROC gain appears on Banking77 and Clinic150. Both have fresh clusters (2375 and 2392). This belongs to a later stage. [OBS:process/directives.md]

**From candidate B**
- **Corrected and spoiled fractions**, which expose cancellation behind a near-zero net change. These are now combined into the single reversal test. [INFER]
- **Frozen precedence** between "positive lower bound" and "inside ±0.02", decided before scores are read. Both intervals are always reported, together with whether the 90% interval establishes a gain greater than 0.02. [INFER]
- **Equal weights over the 15 pairs and 4 maps** as the primary average. Every pair and map is reported separately at both budgets.
- **Within-gold-class question resampling** that carries every arm, budget and map with each sampled question.
- **Hand-checkable fixture.** Class a has scores {3, 1} and class b has {2, 0}, giving AUROC 3/4. Exchanging the middle scores corrects exactly one comparison and gives AUROC 1. Both reviewers checked these values. [INFER]
- **Per-arm, per-map agreement gate.** A failed gate blocks attribution to generated accuracy, but still allows an ordering result about the scored labels. Both reviewers endorse this. [INFER]
- **Generated-output report.** For each budget and map, report generated accuracy, valid wrong labels, invalid outputs, and the class identities of corrected and spoiled generations.
- **Literature framing.** Zhao et al. showed that prompt-induced label bias shifts few-shot accuracy in GPT-2 and GPT-3. This makes answer preference a credible rival explanation, but gives no evidence about compression on TREC. [FACT:arXiv:2102.09690]
- **R2's added requirement: an end-to-end tokenization check.** For one question, recompute a label score token by token and confirm that the final label token and the terminator are included. A score-level AUROC fixture cannot catch a scorer that drops the final token. [INFER]

## 3. Conflicts (not resolved by argument)

| Conflict | Candidate A | Candidate B | Cheapest resolving action and cost |
|---|---|---|---|
| Hardware | L40S (implied by the R17 cost) | A100-80GB, up to 12 GPU-hours | Document check against CHARTER §5 and the directives, which place probes on L40S. C-0008 and R17 also ran on L40S. Cost 0; L40S is adopted. Then time a one-question smoke test before fixing the GPU-hour figure. |
| Pair weighting | Weighted by count (ambiguous) | Equal weights over 15 pairs | Compute both on the same scores (CPU only, minutes). Equal weighting is frozen as primary and comparison-count weighting as secondary. |
| Can one run separate all three mechanisms? | Yes, using AUROC, the offset gap and κ_q | No: C-0024 and C-0026 predict the same reversal counts, so the question is deferred to T01 | Measured in the same run: κ_q and the reversal test against the three-pass FP16 noise floor. If the floor is too wide to resolve κ_q − κ_noise against 0.10, the C-0024/C-0026 split stays open. No extra cost. |

## 4. Dropped

- **Candidate A's mechanism rules as written.** R2 judged this a fatal flaw.
  - A net AUROC change within ±0.02 combined with question-varying shifts would have supported C-0026 even when corrected and spoiled comparisons cancel. Cancellation directly violates order preservation.
  - The C-0024 rule omitted the ledger's κ_q ≤ 0.10 requirement.
  - The replacement is the decision table below, where cancellation is a subcase of equivalence.
- **s0le as a known-answer control.** R2 points out that equal generated accuracy does not constrain AUROC, so a large ordering change in s0le would be a legitimate finding, not an instrument fault. s0le remains a comparator only.
- **Candidate A's "partly closed" prediction for C-0026.** R1 found it untestable. It is replaced by the κ_q threshold.
- **Candidate B's A100 default.** The reasons are in Conflicts: it would break hardware comparability with C-0008 and R17.
- **Candidate B's plan to leave order preservation unresolved when many comparisons reverse.** R2 judged it too cautious: reversals beyond noise count against strict order preservation for the affected comparisons.

## 5. Ranked shortlist

1. **The six-class TREC coarse ordering diagnostic (merged design; preregistration below).** It is the only experiment that separates C-0025 from both rivals and exposes cancellation, and its scores are shared with T01. It needs at most 10 L40S GPU-hours, or less if the archive covers parts of it.
2. **Demonstration-context resampling (candidate A's Proposal 3).** It tests whether the effect is sensitive across three new demonstration draws. Run it only if rank 1 gives a nonzero AUROC change. Cost is about 3 GPU-hours.
3. **P-main train-split replication (candidate A's Proposal 2).** It is a generality check only and cannot overturn rank 1. It is conditional on a nonzero rank-1 result, and costs about 12 GPU-hours.

## 6. Knowledge updates

```claims-jsonl
{"op":"update","id":"C-0025","notes":"Iter-6 synthesis (thread T02): C-0025 (compression improves within-pair question ordering on TREC coarse vs FP16) is tested by a six-class terminated-label scoring of the 175 archived TREC coarse questions x 4 R17 label maps on L40S, contrasting the knapsack with FP16 pass 1 at 5.762 GiB (primary) and 5.155 GiB. Primary statistic: pairwise log-odds AUROC change, equal weights over 15 class pairs and 4 maps, intervals from within-gold-class query-cluster bootstrap. Support requires a 95% lower bound above 0, a 90% interval not contained in +/-0.02, and positive point estimates at 5.155 GiB and for the mean of the 3 renamed maps; whether the 90% lower bound exceeds 0.02 is reported separately. A 90% interval inside +/-0.02 records practical equivalence of the average ordering change on these 175 questions and 4 maps, which still allows small positive or pair-specific gains."}
{"op":"update","id":"C-0026","notes":"Iter-6 synthesis (thread T02): C-0026 (order-preserving, question-dependent log-odds changes explain the TREC coarse gain) is consistent only if the average AUROC change is practically equivalent (90% interval inside +/-0.02), the reversal fraction (corrected plus spoiled cross-class comparisons) does not exceed the largest FP16-pass-versus-FP16-pass reversal fraction by a 95% lower bound above 0.02, and kappa_q minus its FP16 noise floor has a 95% lower bound above 0.10, where kappa_q is the pooled within-pair variance of question log-odds changes around the pair offset divided by the variance of FP16 log-odds. Reversals beyond noise count against strict order preservation for the affected comparisons."}
{"op":"update","id":"C-0024","notes":"Iter-6 synthesis (thread T02 supplies scores; thread T01 decides): the held-out residual accuracy gap for C-0024 (constant per-pair class-preference offset) is defined as held-out accuracy of offset-corrected knapsack minus held-out accuracy of offset-corrected FP16, averaged over the 4 label maps, where 6 per-class additive offsets are fitted separately for each arm, budget and map by maximizing gold-label softmax log-likelihood on training folds of a 5-fold split by E-0001 normalized-query clusters. C-0024 additionally requires no reversals beyond the FP16 noise floor and a 95% upper bound of kappa_q minus noise at most 0.10."}
{"op":"update","id":"C-0020","notes":"Iter-6 synthesis (thread T02): the question of whether the TREC coarse knapsack gain over FP16 includes improved within-pair ordering is addressed by the six-class terminated-label ordering diagnostic preregistered in iteration 6 (L40S, at most 10 GPU-hours), which reports AUROC change, corrected and spoiled fractions, kappa_q and the held-out offset gap per class pair, per map and per budget."}
```

```refs-jsonl
{"id":"arXiv:2102.09690","title":"Calibrate Before Use: Improving Few-Shot Performance of Language Models"}
```

~~~prereg
# Preregistration — TREC coarse six-class ordering diagnostic (C-0025)

**In plain words:** On TREC coarse, the compressed knapsack model answers 0.789 of 175 archived questions correctly, against 0.680 for the full-precision FP16 model. We score all six answer labels for every question to test three accounts of that gap. Either the compressed model separates question classes better, or it shifts a constant preference toward some labels, or it changes scores question by question without changing their order. The result tells the main thread whether this gain is something a fidelity-to-FP16 metric could ever reward.

- Type: discriminative
- Target claims: C-0025 (primary); C-0024 and C-0026 (scores shared, with thread T01 deciding C-0024); parent question C-0020
- Question: Relative to FP16, does the knapsack improve the average within-class-pair ordering of the 175 archived TREC coarse questions across four fixed label maps?

## Hypotheses under test & predictions
| Hypothesis (claim id) | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| C-0025: better within-pair ordering | At 5.762 GiB the 95% lower bound of the AUROC change is above 0 and the 90% interval is not inside ±0.02; point estimates are positive at 5.155 GiB and for the renamed-map mean | 90% interval inside ±0.02, or 95% upper bound ≤ 0 |
| C-0024: constant per-pair offset | AUROC change inside ±0.02; reversal test negative; 95% upper bound of κ_q − κ_noise ≤ 0.10; held-out residual gap 90% interval inside ±0.02 | Any of these fails with a resolved interval |
| C-0026: order-preserving, question-dependent shift | AUROC change inside ±0.02; reversal test negative; 95% lower bound of κ_q − κ_noise > 0.10 | Reversal test positive, or 95% upper bound of κ_q − κ_noise ≤ 0.10 |

The reversal test is a single test: it is positive if the 95% lower bound of [R(knapsack vs FP16 pass 1) − R_noise] exceeds 0.02. Here R is the fraction of cross-class comparisons that are corrected plus spoiled, and R_noise is the largest R among the three pairs of FP16 reference passes.

## Design
- Manipulated variable: arm. The arms are FP16, the intact knapsack at 5.155 and 5.762 GiB, and s0le (the prose-search pick) at 5.155 and 5.762 GiB.
- Controlled variables:
  - the 175 unique TREC coarse prompts, built by `tests/rename_probe.py`;
  - the 4 maps (identity plus 3 R17 fixed-point-free renamings), rebuilt by `tests/analysis/rename_maps.py`;
  - the original demonstration order;
  - the 16K context;
  - L40S hardware;
  - `torch.no_grad`.
- Strongest simple baseline: FP16 pass 1.
- Model / data: Qwen3-8B, the archived TREC coarse verdict questions only. This is a labelled diagnosis, not selection.
- Seeds: three FP16 reference passes that differ deliberately:
  - pass 1 is the standard run;
  - pass 2 runs on the same node with a different batch composition and prefix-cache setting;
  - pass 3 runs on a different L40S node.

  The bootstrap uses 10,000 resamples with a fixed seed.
- Archive step (0 GPU-hours, checked separately for each conclusion):
  - (a) The ordering contrast needs all six terminated label scores for FP16, the knapsack at both budgets and s0le at both budgets, under all 4 maps, with matching prompt hashes.
  - (b) Numerical variability needs three aligned FP16 passes.
  - (c) Generation agreement needs stored greedy outputs whose stopping convention matches the scorer's terminator.

  Run only the passes that are missing. If (a) is complete but (b) is missing, run the FP16 passes before any mechanism decision. If only (c) is missing or mismatched, the ordering result stands but nothing is attributed to generated accuracy until matching greedy outputs are regenerated.
- Known-answer / sanity tests (any failure makes the outcome I, inconclusive):
  1. The identity-map prompt hash reproduces the stored R17 hash.
  2. End-to-end tokenization: for one question, a token-by-token recomputation matches the scorer to 1e-3 nats and includes the final label token and the terminator.
  3. Fixture F1: adding a constant to every pair score leaves AUROC change = 0, reversals = 0 and κ_q = 0.
  4. Fixture F2: the strictly increasing nonlinear map ℓ′ = 1.5ℓ + 0.2ℓ³/s², where s is the standard deviation of FP16 ℓ within the pair, gives AUROC change = 0, reversals = 0 and κ_q ≥ 0.25. The bound holds because cov(ℓ, ℓ³) ≥ 0, so the residual variance is at least 0.25·V_ref.
  5. Fixture F3: with scores {3, 1} for class a and {2, 0} for class b, AUROC = 3/4. Exchanging the middle scores corrects exactly one comparison and gives AUROC = 1.
  6. Smoke test on one question before any submission, timed to fix the GPU-hour estimate.

## Metrics
- Primary: the pairwise log-odds AUROC change, knapsack minus FP16 pass 1, at 5.762 GiB, with equal weights over 15 pairs × 4 maps. Both its 95% and 90% bootstrap intervals are reported (within-gold-class query-cluster resampling, carrying every arm, budget, map and pass with each question).
- Secondary:
  - the same quantity at 5.155 GiB and for s0le;
  - the comparison-count-weighted (n_a·n_b) average;
  - every pair × map value at both budgets;
  - whether the 90% lower bound exceeds 0.02;
  - corrected, spoiled and reversal fractions;
  - κ_q and κ_noise;
  - the held-out residual accuracy gap, computed for T01;
  - greedy generated accuracy, valid wrong labels and invalid outputs;
  - the class identities of corrected and spoiled generations;
  - the per-arm, per-map greedy-versus-argmax agreement, with a 95% gate for attribution only.

## Decision rule (outcome → next action)
Rows are evaluated in order, and the first match applies.

| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| I: any sanity test fails | Instrument not trusted | none | S1 (fix and rerun) |
| S: 95% LB > 0 at 5.762, 90% interval not inside ±0.02, positive point estimates at 5.155 and for the renamed-map mean | Knapsack improves average within-pair ordering on this panel | C-0025 → supported after audit (note whether gain > 0.02 is established); C-0024 and C-0026 weakened for TREC coarse | S3 (theory of why compression can improve discrimination); queue shortlist items 2 and 3 |
| E-cancel: 90% interval inside ±0.02 and reversal test positive | Average equivalent, but compression reorders many comparisons that cancel out | C-0025 → refuted for the average on this panel (pair-specific gains still possible); both strict offset and order-preserving accounts contradicted for the affected comparisons | S1 (diagnose which pairs reverse) |
| E-shift: 90% interval inside ±0.02, reversal test negative, 95% LB of κ_q − κ_noise > 0.10 | Order kept, but scores change question by question | C-0025 → refuted for the average; C-0026 consistent (evidence passed to its owner) | S3 (mechanism of the shift) |
| E-offset: 90% interval inside ±0.02, reversal test negative, 95% UB of κ_q − κ_noise ≤ 0.10 | Constant-offset-like change | C-0025 → refuted for the average; residual gap and κ_q handed to T01 for C-0024 | T01 decides; T02 closes |
| E-open: 90% interval inside ±0.02, other tests unresolved | Average equivalent; mechanism unresolved | C-0025 → refuted for the average; C-0024 and C-0026 unchanged | S1 |
| N: 95% UB ≤ 0 at 5.762 | Compression does not improve ordering | C-0025 → refuted after audit | close T02 |
| I: none of the above | Insufficient precision or contradictory directions | C-0025 stays hypothesized; report limiting pairs and interval widths | S1 |

## Budget
- Max GPU-hours: 10 L40S GPU-hours (7 scoring runs at about 0.5 h each, plus optional matched greedy regeneration and the smoke test). Abort and re-plan if the smoke test implies more than 10.
- Max wall-clock: 48 h, including queue time.

## Pseudocode
```
check_archive()  -> coverage flags (a) ordering, (b) 3 FP16 passes, (c) greedy outputs w/ matching terminator
smoke_test(one question, L40S); assert token-level recompute matches; time it
for arm in missing_runs: scores[arm] = score_6_labels(175 prompts x 4 maps)  # one 16K prefill, 6 continuations
assert prompt_hash(identity) == stored; run fixtures F1, F2 (kappa>=0.25), F3 (0.75 -> 1.0)
for pair in 15, map in 4: ell = s[a]-s[b]; AUROC, corrected, spoiled per arm vs FP16 pass1
R_noise = max R over FP16 pass pairs; kappa_noise = max kappa over FP16 pass pairs
kappa = sum V_res / sum V_ref  (V_ref = var of FP16 ell within pair)
offsets: per arm/budget/map, 6 bias terms, 5-fold by E-0001 clusters -> held-out residual gap
bootstrap 10000: resample clusters within gold class, carry all arms/budgets/maps/passes
apply decision table in order; report every pair x map x budget and the generated-output tables
```
~~~

~~~brief
**What changed.** Nothing has been measured yet. We now have one frozen diagnostic that can tell apart three explanations of why the compressed model beats full precision on TREC coarse question classification.
**Question.** On 175 archived TREC coarse questions, the knapsack configuration scores 0.789 accuracy against 0.680 for the 16-bit full-precision model (FP16). Does it rank questions within each pair of classes better, or does it only shift label preferences?
**Result.** The plan is to score all six class labels for every question under four label renamings and three model configurations, all on L40S GPUs. The configurations are FP16, the knapsack, and the prose-search pick (a second compressed configuration whose accuracy matched FP16). From those scores we compute:
- the change in area under the receiver operating characteristic curve (AUROC) for each class pair;
- the comparisons that were corrected and spoiled;
- how strongly score changes vary from question to question.

Three FP16 passes set the noise floor.
**Why we think so.** Reasoning only. A constant preference shift cannot change ranking, so the ranking measurement separates the explanations.
**What would prove it wrong.** If the average ranking change lies within ±0.02, ranking did not improve on average for these 175 questions and four maps. Small or pair-specific gains would still be possible.
**Disagreements.** The two models disagreed on whether one run can separate the two preference-shift explanations. The design measures this directly.
**Next.** Archive check (0 GPU-hours), then at most 10 L40S GPU-hours.
~~~