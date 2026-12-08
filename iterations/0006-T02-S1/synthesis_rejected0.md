# Synthesis — Iteration 6, Stage S1 (Diagnose), thread T02: does compression improve within-pair ordering of TREC coarse questions?

## Summary
Both candidates propose the same core experiment for C-0025, the hypothesis that the knapsack compression allocation ranks TREC coarse questions better than FP16 (the unquantized 16-bit model) within each pair of classes. The test scores all six terminated class labels with teacher forcing on the 175 archived TREC coarse prompts under the four R17 label maps. It then compares the knapsack-minus-FP16 change in pairwise log-odds AUROC (area under the ROC curve). Candidate A adds a measured noise floor, a question-dependent shift ratio (κ_q), an s0le comparator arm, coordination with thread T01, and two conditional follow-ups. Candidate B adds a frozen interval-precedence rule, a split of the AUROC change into corrected and spoiled comparisons, resampling of whole questions within gold class, and a hand-checkable numeric fixture.

The reviewers split. One prefers A with B's additions. The other prefers B and calls A's mechanism-decision rules fatally flawed, because cancelling reversals could satisfy both the C-0024 and the C-0026 rules. The merged design below takes the shared measurement and repairs that flaw using B's corrected/spoiled counts. I am confident the merged experiment discriminates C-0025 from its rivals. Which hypothesis wins is unknown.

---

## 1. Convergent (both candidates)

- **Instrument.** For every prompt, arm and label map, compute the teacher-forced log-likelihood of each complete mapped class label including its end marker ("terminated log-likelihood"). From these scores, compute the pairwise log-odds AUROC for each class pair (a, b) over questions whose gold label is a or b, and take the knapsack-minus-FP16 contrast. [OBS:candidates/A.md] [OBS:candidates/B.md]
- **Why this discriminates.** Adding a constant per-pair offset leaves every within-pair ordering, and therefore the AUROC, unchanged. Greedy accuracy cannot separate a class-preference offset (C-0024) from improved discrimination (C-0025), but this measurement can. [INFER]
- **Panel.** The 175 unique archived TREC coarse verdict prompts (Qwen3-8B, 16K context), the identity map plus the three R17 fixed-point-free renamings, and intact knapsack comparators at 5.762 GiB and 5.155 GiB against FP16. TREC coarse has no fresh clusters, so the result is a labelled mechanism diagnosis only. It cannot feed calibration, metric design or selection. [OBS:knowledge/claims.jsonl] [OBS:candidates/A.md]
- **Motivating observation.** C-0008 records 0.789 accuracy for the knapsack at both budgets against 0.680 for FP16. The gap is about 19 of 175 prompts. [OBS:context/PROJECT_recent.md]
- **Archive-first step.** Before any GPU use, check whether the stored R17 outputs already contain all six terminated label scores with matching prompt hashes. If they do, the analysis costs 0 GPU-hours. Both candidates expect that R17 stored only old-versus-new name odds, but this is unverified. [OBS:candidates/A.md] [OBS:candidates/B.md]
- **Agreement gate.** The 95 % agreement between greedy generation and the argmax over terminated label scores is required before the score result can explain the generated-accuracy gain. [OBS:knowledge/claims.jsonl]
- **Known-answer fixtures.** A constant offset must leave AUROC unchanged. A strictly increasing, question-dependent transform must also leave AUROC unchanged, which shows that offset invariance alone does not identify C-0024. [OBS:candidates/A.md] [OBS:candidates/B.md]
- **Existing margins.** The equivalence margin ε_O = ±0.02 AUROC comes from the ledger (C-0020/C-0024/C-0025). Neither candidate introduces new margins. [OBS:knowledge/claims.jsonl]

## 2. Divergent (one candidate only, survived review)

**From A:**
- **Repeated FP16 scoring for a noise floor.** Both reviewers endorse this. Reviewer 1 warns that a deterministic re-run on the same GPU may give a floor of exactly zero. The floor should therefore come from a realistic perturbation (a different L40S instance and a different batch order), or the run should report that scoring is bitwise deterministic. [OBS:candidates/A.md] [INFER]
- **κ_q, the question-dependent shift ratio.** κ_q separates C-0024 (constant offset) from C-0026 (question-dependent shifts that preserve ordering). Both reviewers note that A's definition becomes 0/0 under a pure offset. The merged design fixes the denominator to the FP16 within-pair score variance (see the prereg). [OBS:candidates/A.md] [INFER]
- **Residual accuracy gap after cross-fitted per-class offsets.** Offsets are fitted with 5-fold cross-fitting split by query cluster. This readout is needed for C-0024's registered prediction. [OBS:candidates/A.md]
- **s0le arm.** s0le is the prose-search (J-search) pick, whose accuracy matches FP16's 0.680 at 5.762 GiB. It stays as a comparator. Its role as a known-answer control is disputed (see Conflicts). [OBS:candidates/A.md]
- **Shared run with T01.** One run serves both threads. T01 owns C-0024 and needs the same scores. [OBS:candidates/A.md]
- **Proposal 2, conditional.** Replicate on 500 disjoint TREC train-split questions ("P-main", registered as replication-only), about 8 GPU-h. It can add generality but cannot overturn a verdict-item result. [OBS:candidates/A.md] [OBS:knowledge/claims.jsonl]
- **Proposal 3, conditional.** Resample the 16K demonstration set three times, about 2 GPU-h. Reviewer 2 notes that sign stability across three draws cannot by itself establish a model-wide property, because a context interaction can change the size of an effect without changing its sign. Any follow-up should report effect sizes per draw, not only signs. [OBS:candidates/A.md] [INFER]
- **Significance for the main thread.** A supported C-0025 would show that the TREC gain departs from FP16 rather than approaching it, so no fidelity-to-FP16 metric could reward it. [INFER]

**From B:**
- **Frozen interval precedence.** Both intervals are always reported. Equivalence (the 90 % interval inside ±0.02) counts as practical equivalence even when the 95 % lower bound is above 0. Both reviewers endorse this. It resolves the conflict in the ledger between C-0025's prediction and its falsifier. [OBS:candidates/B.md]
- **Corrected and spoiled fractions.** Report the fraction of cross-class comparisons that the knapsack corrects and the fraction it spoils relative to FP16, not only the net change, so that cancellation is visible. Both reviewers endorse this. [OBS:candidates/B.md]
- **Equal weights over the 15 class pairs and the 4 maps.** A wrote "weighted by count", which is ambiguous. Reviewer 2 prefers equal weights, and the merged design adopts them. [OBS:candidates/B.md]
- **Paired bootstrap.** Resample unique questions within gold class, carry every arm, budget and map with each sampled question, and rebuild the comparisons. Resampling question pairs would overstate independence. [OBS:candidates/B.md]
- **Numeric fixture.** Class a has scores {3, 1} and class b has {2, 0}, so AUROC = 3/4. Swapping the middle scores corrects exactly one comparison, giving AUROC = 1. Both reviewers verified this. [OBS:candidates/B.md]
- **Gate failure is scoped.** A failed agreement gate blocks attribution to generated accuracy, but the ordering result about the scored labels remains interpretable. Both reviewers endorse this. [OBS:candidates/B.md]
- **Per-arm generation report.** For each arm and map, report greedy accuracy, valid wrong labels, invalid outputs, and the class identities of corrected and spoiled generations. [OBS:candidates/B.md]
- **Literature context.** Zhao et al. showed that prompt-induced label bias shifts few-shot accuracy in GPT-2 and GPT-3. This makes an answer-preference explanation plausible, but it is not evidence about compression on TREC. [FACT:arXiv:2102.09690]

**Reviewer-added clarifications adopted:**
- "Same direction under renaming" must be defined before scoring. The merged definition: the mean over the three renamed maps is positive, and per-map estimates are reported.
- Fixtures on scores must be complemented by an end-to-end tokenization check: the identity-map prompt hash must match, and every label's final token plus terminator must be scored. A scorer that drops a label's final token could still pass the score-only fixtures. [INFER]

## 3. Conflicts (not resolved by argument)

| # | Conflict | Cheapest resolving action | Cost |
|---|---|---|---|
| 1 | **Is A's mechanism decision fatally flawed?** Reviewer 2 says yes: if corrected and spoiled comparisons cancel, the net AUROC change is about 0 and κ_q is high, which satisfies A's C-0026 rule while violating order preservation. A's C-0024 rule also omits the registered κ_q ≤ 0.10 requirement. Reviewer 1 found no fatal flaw. | Logically settled by adding a gate to the decision rules: corrected plus spoiled fractions must not exceed the noise floor before either order-preserving account (C-0024 or C-0026) can be called consistent. Whether real data shows cancellation is answered by the experiment itself. | 0 (design change) |
| 2 | **Is s0le a known-answer control?** A says an AUROC change near 0 is expected for s0le because its accuracy equals FP16's. Reviewer 2 says equal accuracy does not constrain ordering, so a large s0le change would be a finding, not an instrument failure. | Keep s0le as a reported comparator, not as a pass/fail gate. Instrument validity rests on the fixtures and the noise floor. | 0 |
| 3 | **Should B's case be left unresolved?** B would leave the order-preserving explanation unresolved when reversals are large. Reviewer 2 argues that reversals beyond measured noise are direct evidence against strict order preservation on those comparisons. | Adopted in the decision rule: reversals beyond the floor are recorded against C-0026's order-preservation premise. This needs the repeated FP16 scoring. | ~0.5 GPU-h |
| 4 | **Hardware.** B's planning estimate assumes A100-80GB. A, both reviewers and C-0008 use L40S. | Run every arm, including FP16, on L40S. Time a one-prompt smoke test before fixing the budget. | <0.1 GPU-h |
| 5 | **Pair weighting.** A uses count weights; B uses equal weights. | Freeze equal weights as primary and report count-weighted values as secondary. | 0 |

## 4. Dropped
- **Nothing dropped for fabrication or graveyard duplication.** Both reviewers found no fabrication. The single citation (arXiv:2102.09690) was verified and already exists in project refs. Neither candidate builds hybrids or knapsack-matched configurations (G-0138, G-0140).
- **A's claim to "separate all three hypotheses with the original rules"** is dropped. The reason is Reviewer 2's ambiguity argument: the same observations could trigger both mechanism decisions. It is replaced by the gated rules in the prereg.
- **A's "partly closed" C-0026 row** is dropped because it is not a testable prediction (Reviewer 1).
- **s0le as a pass/fail instrument check** is dropped (see Conflict 2).

## 5. Ranked shortlist
1. **Merged six-label rescoring on the R17 TREC coarse panel, shared with T01, about 4 GPU-h (0 if the archive suffices).** It is the only experiment that directly separates improved ordering (C-0025) from offset and shift accounts, and it exposes cancellation.
2. **P-main replication (500 disjoint train-split questions), about 8–12 GPU-h, run only if item 1 supports C-0025.** It adds generality but cannot overturn item 1.
3. **Demonstration-set resampling (3 draws), about 2–3 GPU-h, run only if item 1 is positive.** It separates a model property from a context interaction. Effect sizes must be reported per draw, not only signs.

## 6. Knowledge updates

```claims-jsonl
{"op":"update","id":"C-0025","notes":"Iteration 6 (S1) froze a discriminating test: six-label terminated log-likelihood rescoring on the 175 archived TREC coarse prompts under four label maps on L40S, equal pair weights, within-gold-class question bootstrap, and interval precedence (90% CI inside +/-0.02 means practical equivalence and falsifies C-0025 even if the 95% lower bound exceeds zero). Corrected and spoiled comparison fractions are reported beside the net AUROC change."}
{"op":"update","id":"C-0026","notes":"Iteration 6 (S1): C-0026 can only be judged consistent if the corrected plus spoiled comparison fractions do not exceed the FP16 re-score noise floor; reversals beyond that floor count against its order-preservation premise. kappa_q is now defined as within-pair variance of the knapsack-minus-FP16 pair-score change divided by within-pair variance of the FP16 pair score."}
{"op":"update","id":"C-0024","notes":"Iteration 6 (S1): the shared T02 rescoring run supplies C-0024's readouts; C-0024 is consistent only if AUROC equivalence, kappa_q upper bound <= 0.10, residual-gap equivalence, and corrected plus spoiled fractions within the noise floor all hold together."}
```

```refs-jsonl
{"id":"arXiv:2102.09690","title":"Calibrate Before Use: Improving Few-Shot Performance of Language Models"}
```

~~~prereg
# Preregistration — E-(next): Six-label rescoring of TREC coarse ordering, knapsack vs FP16

**In plain words:** The compressed "knapsack" model gets about 19 more of 175 TREC coarse questions right than the unquantized FP16 model. We test whether it actually separates question classes better, or only shifts which class it prefers. We score all six class names for every question and count how often each model ranks a question of class a above a question of class b on the a-versus-b score. A real gain in that ranking supports better discrimination (C-0025). An unchanged ranking points to a preference shift (C-0024 or C-0026).

- Type: discriminative
- Target claims: C-0025 (primary, T02); C-0024 (T01) and C-0026 (reported, shared run); parent C-0020
- Question: Does the knapsack allocation raise pairwise log-odds AUROC over FP16 on the archived TREC coarse prompts, beyond the ±0.02 equivalence margin?

## Hypotheses under test & predictions
| Hypothesis (claim id) | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| C-0025 improved within-pair ordering | At 5.762 GiB the 95% lower bound of ΔAUROC is > 0, the 90% CI is not inside ±0.02, the point estimate is positive at 5.155 GiB, and the mean over the 3 renamed maps is positive | 90% CI inside ±0.02 (equivalence), or 95% upper bound ≤ 0 |
| C-0024 constant per-pair offset | ΔAUROC 90% CI inside ±0.02; κ_q 95% upper bound ≤ 0.10; residual accuracy gap after cross-fitted offsets has a 90% CI inside ±0.02; corrected and spoiled fractions each ≤ the FP16 noise floor | Any of these fails with a resolved interval |
| C-0026 order-preserving question-dependent shifts | ΔAUROC 90% CI inside ±0.02; κ_q 95% lower bound > 0.10 above the floor; corrected and spoiled fractions each ≤ the noise floor | κ_q upper bound ≤ 0.10, a resolved ΔAUROC outside the margin, or reversals above the floor |

## Design
- Manipulated variable: compression arm (FP16; knapsack at 5.762 and 5.155 GiB; s0le at 5.762 and 5.155 GiB).
- Controlled variables: Qwen3-8B, 16K context, the original R17 demonstration set and order, the same 175 prompts, 4 label maps (identity plus the 3 R17 renamings rebuilt by `tests/analysis/rename_maps.py`), L40S for every arm, `torch.no_grad`, and a single prefill per prompt with the 6 continuations scored from the cached prefix.
- Strongest simple baseline: FP16 (the teacher). s0le is reported as a comparator, not as a pass/fail control.
- Model / data: archived R17 TREC coarse verdict prompts (175 × 4 = 700 prompt–map pairs). Step 0: if the `save/rename` archive already holds all six terminated label scores with matching prompt hashes, analyze it with 0 GPU-h.
- Seeds: scoring is deterministic in principle. Variability comes from 3 FP16 scoring passes (two on different L40S instances, one with a shuffled batch order). The noise floor is the maximum pairwise FP16-vs-FP16 ΔAUROC and corrected/spoiled fractions across these passes. If the floor is bitwise zero, report it as such. Bootstrap: 10,000 resamples of unique questions within gold class, carrying all arms, budgets and maps.
- Known-answer / sanity tests (a failure of any of tests 1–4 means the run is inconclusive):
  1. The identity-map prompt hash reproduces the stored hash, and the label tokenization end-to-end check confirms every label's final token plus terminator is scored.
  2. F1: a constant per-pair offset added to real FP16 scores gives ΔAUROC = 0, κ_q = 0, and zero corrected/spoiled comparisons.
  3. F2: a strictly increasing nonlinear, question-dependent transform gives ΔAUROC = 0, κ_q > 0.10, and zero corrected/spoiled comparisons.
  4. F3 numeric: class a has scores {3, 1} and class b has {2, 0}, so AUROC = 0.75. Swapping the middle scores gives AUROC = 1.00, with exactly 1 of 4 comparisons corrected.
  5. Agreement gate: the argmax over the 6 terminated labels agrees with the stored greedy generation on ≥ 95% of prompts, checked separately for each arm and map. Failure blocks only attribution to generated accuracy; the ordering result remains valid.

## Metrics
- Primary: ΔAUROC (knapsack − FP16) at 5.762 GiB, defined as follows. For each class pair (a, b) and map m, take s_q = log p(a) − log p(b) over questions with gold label in {a, b}. AUROC is the fraction of (a-question, b-question) pairs with s_a > s_b, with ties counted as ½. Pairs and maps are weighted equally (15 pairs × 4 maps).
- Secondary:
  - Corrected and spoiled fractions of cross-class comparisons, with half credit for tie transitions.
  - ΔAUROC at 5.155 GiB; identity-map estimate; mean over the renamed maps; each map separately; count-weighted ΔAUROC.
  - κ_q = Σ_{pair,map} Var_q(δ_q) / Σ_{pair,map} Var_q(s_q^FP16), where δ_q = s_q^knapsack − s_q^FP16 and variances are taken within each (pair, map).
  - Residual held-out accuracy gap after per-class log-likelihood offsets, fitted per arm with 5-fold cross-fitting split by query cluster (the single shared clustering from E-0001).
  - The same metrics for s0le.
  - Greedy accuracy, valid wrong labels, invalid outputs, and the class identities of corrected and spoiled generations, for each arm and map.

## Decision rule (outcome → next action)
| Outcome (primary budget 5.762 GiB, applied in this order) | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| Any of sanity tests 1–4 fails | Instrument invalid | none | fix instrument; S1 |
| 90% CI inside ±0.02 | Practical equivalence (even if the 95% lower bound > 0) | C-0025 → refuted after audit; evaluate C-0024 and C-0026 with the rules in the hypothesis table | S3 (label-prior / shift mechanism), shared with T01 |
| 95% upper bound ≤ 0 | Knapsack orders no better than FP16 | C-0025 → refuted after audit | S3 |
| 95% lower bound > 0, 90% CI not inside ±0.02, 5.155 point estimate > 0, renamed-map mean > 0 | Improved discrimination on the archived panel | C-0025 → supported after audit; attribution to generated accuracy only if the gate passes | S3 (why compression error could improve discrimination); queue P-main replication and demo resampling |
| Net ΔAUROC equivalent but corrected/spoiled above the floor | Cancelling reversals | C-0025 refuted; C-0026's order-preservation premise counts as violated; C-0024 not supported | S1 on the reversal structure |
| Anything else (wide CI, budget or map reversal) | Inconclusive | C-0025 stays hypothesized; report the limiting class counts and interval widths | S1 |

## Budget
- Max GPU-hours: 8 L40S GPU-h (estimate about 4: 7 scoring runs × about 0.5 h; 0 if the archive suffices)
- Max wall-clock: 2 days

## Pseudocode
```
if archive_has_all_six_terminated_scores_with_matching_hashes(): S = load_archive()
else:
    smoke_test(one_prompt, L40S); assert prompt_hash_matches and terminator_scored
    for arm in [FP16 x3 passes, knap_5.762, knap_5.155, s0le_5.762, s0le_5.155]:
        for prompt, map in panel(175, maps=4):
            kv = prefill(prompt[map]); S[arm,prompt,map] = {c: logp(label_c + term | kv) for c in 6}
run_fixtures(F1, F2, F3_numeric) or abort
floor = max over FP16 pass pairs of (|dAUROC|, corrected, spoiled)
for arm in compressed: compute dAUROC (equal weights), corrected, spoiled, kappa_q, residual_gap(5-fold, cluster split)
CI = bootstrap(10000, resample unique questions within gold class, carry all arms/maps)
gate = argmax_agreement(arm, map) >= 0.95
apply decision table in fixed order; report all intervals regardless
```
~~~

~~~brief
**What changed.** We now have one frozen test that can tell whether the compressed model actually separates TREC coarse question classes better than the unquantized model, or only shifts which class it prefers. Nothing has been measured yet.

**Question.** Why does the knapsack compression configuration score 0.789 accuracy on TREC coarse question classification, against 0.680 for the unquantized 16-bit model (about 19 of 175 questions)?

**Result.** Both models proposed the same experiment. It scores all six class names for each of the 175 archived questions under four label-renaming maps, then measures how often each model ranks a class-a question above a class-b question (pairwise AUROC, area under the ROC curve). A rise in this ranking means better discrimination. A pure class-preference shift leaves the ranking unchanged. The run also reports which comparisons improve and which get worse, so cancelling changes stay visible.

**Why we think so.** Reasoning only. The logic is checked by hand-computable synthetic fixtures inside the run. A verified paper (Calibrate Before Use) shows that preference shifts can change few-shot accuracy, so the rival explanation is credible.

**What would prove it wrong.** If the ranking change stays within ±0.02 AUROC (90 % interval), improved discrimination is ruled out.

**Disagreements.** One reviewer judged one model's rules for choosing between the two "preference shift" explanations ambiguous when improvements and degradations cancel. That has been fixed with an extra gate. The models also disagree on whether the prose-search pick is a valid control. It is now only reported.

**Next.** First, check whether stored outputs already contain the scores (cost 0). Otherwise, about 4 L40S GPU-hours, shared with the class-preference thread.
~~~