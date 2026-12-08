# Stage S3 synthesis, iteration 14, main thread: competing hypotheses for C-0011

**Summary.** This synthesis merges two independent candidate answers (A and B) and two blind reviews. The target is C-0011: does any pool of configurations generated without the knapsack contain a memory-feasible configuration that beats both the knapsack and the grid at 5.155 and 5.762 GiB? A proposes six mechanistically distinct hypotheses. Two are "boring": memory miscounting, and a small pool combined with verdict variance. Four are mechanisms: error inside the decision subspace, precision thresholds in a few modules, quantization improving on FP16 decisions, and self-consistency under shuffling. B proposes three retrieval-failure mechanisms (address collision, obsolete value, premature termination) and one panel-composition explanation.

The two reviews disagree about which candidate is more useful. One review prefers B for its sharp within-item error signatures and calls A's uniform-sample plan fatally overclaimed. The other prefers A and calls B's retrieval hypotheses mismatched to the target budgets, because archived per-task results put the knapsack's surviving target-budget gains on TREC classification, not json_kv. I keep both sets and record that disagreement as a conflict with a zero-GPU resolving check. Confidence in any single hypothesis is low. No candidate ran a literature search this session, so the novelty of every metric-bearing hypothesis is still unverified, and the 2026-12-02 directive requires that check before preregistration.

Short definitions used throughout:
- **knapsack**: the sensitivity-based baseline allocator.
- **s0le**: the configuration picked by the project's original J-search. J is the prose-fidelity search score.
- **FP16**: the unquantized 16-bit reference model.
- **fresh six-task verdict**: the prospective evaluation on json_kv, kilt_nq, kilt_triviaqa, kilt_hotpotqa, banking77 and clinic150.

---

## 1. Convergent (both candidates)

1. **C-0014 and C-0029 get no new hypotheses here.** C-0014 asks what effect size the prospective verdict can resolve. C-0029 asks whether inferred demonstration exposure wrongly excluded fresh clusters. Both candidates treat these as constraints already handled by the PI's 2026-12-03 fresh six-task decision and by the E-0007 archive audit. Every proof-of-concept (PoC) must therefore be scored on the fresh six-task set or on benchmark-free synthetic prompts. [OBS:process/directives.md]
2. **The existing five-arm pool cannot answer C-0011.** On the five knapsack-independent arms that have verdicts, even a benchmark oracle trails the knapsack by 1.01 and 0.92 macro points at 5.155 and 5.762 GiB. Whether a *different* independent pool contains a winner is open. [OBS:C-0003] [OBS:CHARTER.md]
3. **Hypotheses should be told apart by what goes wrong on an item, not by the macro score.** A does this through FP16-wrong overlap and a four-budget sign pattern. B does it through the identity of the first wrong generated token. [INFER]
4. **One hypothesis in each candidate is an evaluation or verdict artifact.** A's H2 is pool size plus verdict variance. B's hypothesis 4 says changing the task panel changes which configuration looks better. [INFER]
5. **Selection must be frozen before any fresh verdict is read, and benchmark data must never shape a selector.** Both candidates state this, and the charter requires it. [OBS:process/directives.md]

## 2. Divergent (one candidate only, survived review)

### From A

- **H1. Memory-accounting artifact (boring).** The arms might count group-size scales, zero points, pruning masks or KV group rounding differently, so the knapsack could really spend more bytes at the same nominal budget.
  - Unique prediction: recomputing bytes for every stored configuration with one formula puts the knapsack above the other arms at the targets.
  - Falsifier: recomputed bytes are equal within about 0.5% of the budget.
  - Prior: low. The test costs 0 GPU-h and would invalidate every comparison if positive.
  - Review fix, adopted: compare each configuration's *reported* bytes with its *recomputed* bytes and flag any change in eligibility, because feasible configurations may legitimately use different amounts under one cap. G-0143 (an archived part-swap entry) shows overspend checks were already made, finding a hybrid 0.020 GiB over budget. That supports the low prior. [OBS:knowledge/graveyard.jsonl]
- **H2. Small pool plus verdict variance (boring).** The roughly 1-point oracle deficit may be just the best of five correlated J-selected draws compared with one high draw.
  - Prediction: in a metric-free uniform sample, the knapsack falls inside a wide score distribution, and verdict score does not depend on any allocation feature beyond chance.
  - Prior: medium according to A. Review: G-0091 (the parked archive witness test) forecast about 1% prevalence of knapsack-beating configurations and about 300 A100-hours, which argues for a lower prior. The falsifier's "standard deviation under 0.3 macro points" threshold is arbitrary and should come from the paired noise floor in C-0023. [OBS:knowledge/graveyard.jsonl]
- **H3. Error direction relative to the decision subspace.** A decision changes only through the part of final-hidden-state error that lies in the span of the competitors' unembedding differences. FP16-fidelity readings integrate over the whole vocabulary.
  - Prediction: the knapsack has lower in-subspace error energy and higher orthogonal energy than s0le at 5.155 and 5.762 GiB, and the ordering reverses at 4.548 and 5.357 GiB.
  - Nearest previous attempts: the "Margin crossing C, Bayes risk" and "R10 spectral S" graveyard entries.
  - Prior: medium-low.
  - Review fixes, adopted: compare arms on matched prefixes with a common competitor set, and measure free-running outcomes separately. A four-budget match on the over-used historical panel is weak support, while a mismatch is a valid rejection. [INFER]
- **H4. Hinge thresholds in a few modules.** Benchmark damage may be near zero above a per-module bit threshold and large below it. J averages over tokens and documents, which hides these thresholds.
  - Prediction: a piecewise model with at most three module thresholds beats a linear model on held-out configurations, and J-pool arms break at least one threshold.
  - Prior: low-medium.
  - Review fix, adopted: the thresholds must not be fit on fresh verdict items, because that would put benchmark data into selection. They may be fit only on a separate item split or on regenerated items.
- **H5. Quantization improves on FP16 decisions.** Some quantization noise weakens ICL class-prior or recency bias, so any FP16-referenced metric scores a real gain as damage. Evidence: on TREC coarse the knapsack scores 0.789 accuracy against 0.680 for FP16. [OBS:C-0008] Output calibration is known to correct prompt-induced label bias in few-shot models, but that paper says nothing about quantization in these runs. [FACT:arXiv:2102.09690]
  - Prediction: among discordant items, the knapsack-only wins have a higher FP16-wrong share than the s0le-only wins, and this extends beyond TREC coarse.
  - Review fix, adopted: report counts and their contribution to the task score, not only percentages.
  - Overlap: threads T01 and T02 (TREC-coarse mechanism) partly cover this.
- **H6. Self-consistency under answer-preserving perturbations.** The relevant quantity is how stable the arm's own answer stays when demonstrations or documents are shuffled, with no FP16 reference.
  - Prediction: the agreement ordering matches the four-budget sign pattern, and the knapsack is at or above FP16 consistency.
  - Nearest previous attempts: "R6 crossed-context M" and "CRF".
  - Review fix, adopted: record correctness alongside agreement, because a model that always gives the same wrong answer scores perfectly on agreement.
- **M4 probe.** One L40S logit probe on knapsack, s0le, grid and FP16 at all four budgets reads both H3 and H6. A estimates about 4–8 GPU-h, which is reasoning only. One review notes that A's summary says "both targets" while the falsifiers need four budgets, so the probe must cover four. [OBS:candidates/A.md]

### From B

- **B1. Address collision.** Compression makes two keys indistinguishable, so both queries retrieve one physical record, meaning a particular key occurrence at a particular context position.
  - Prediction: under payload exchange, the error follows the record.
  - Prior: medium for retrieval, low for the macro gap.
- **B2. Obsolete value.** The correct address is found, but the superseded payload is emitted.
  - Prediction: under order reversal, the error follows whichever payload is now obsolete, while an unchanged key stays correct.
  - Prior: low.
- **B3. Premature termination.** The stop token outranks the required continuation after a correct prefix.
  - Prediction: excess losses are proper prefixes of the gold answer.
  - Prior: low. B argues this revives G-0137 (the closed format-failure explanation), but one review notes B gives no new observation that contradicts G-0137's finding that ordinary wrong answers dominate.
- **Crossed paired retrieval probe.** Two keys per record, one updated key, both update orders, payloads exchanged across records, and the first wrong decision classified. One generated trace per query separates B1, B2 and B3.
  - Review fixes, adopted: add a shared-prefix condition in which payloads diverge late, to connect the probe to the archived suffix-copy failures (69 of 178 first-token-correct s0le json_kv items failed generation at 4.548 GiB [OBS:C-0006]). Counterbalance record positions. For greedy decoding, count actual stop decisions and record stop-token logits rather than the sampling-probability formula.
- **Design features worth keeping:** lock picks before the fresh verdict, keep residual errors in the denominator, and note that two metrics that pick the same configuration cannot be told apart by its verdict.

## 3. Conflicts (not resolved here)

| Conflict | Position 1 | Position 2 | Cheapest resolving action | Cost |
|---|---|---|---|---|
| Do json_kv retrieval mechanisms (B1–B3) bear on the target gap? | B and one review: yes, through first-wrong-token signatures | A and the other review: no. G-0141 (archived per-task table) shows json_kv +19.0 only at 4.548 GiB; the surviving target gains are trec_fine +7.9 at 5.155 and trec_coarse +9.7 at 5.762 | Read the stored per-task json_kv knapsack-minus-s0le difference and suffix-failure counts at 5.155 and 5.762 GiB | 0 GPU-h, CPU read |
| Can a uniform sample (A's M2) settle C-0011? | A: it "answers C-0011 directly" | Reviews: a finite null cannot rule out a winner in the unsampled space, and G-0091 forecast about 1% prevalence and about 300 A100-h | Read the wall time of the stored `m_helmet200_a100` jobs and combine it with G-0091's prevalence to compute a detection probability per GPU-hour. A run also needs to meet G-0091's revive_if condition (a new mechanism) | 0 GPU-h |
| Which candidate is more useful overall | One review prefers B | One review prefers A | Not resolvable by argument. The first conflict's check largely decides it | as above |

## 4. Dropped

- **A's claim that M2 "answers C-0011 directly".** Dropped as overclaimed: a negative result from a finite sample cannot establish that no winner exists. Review reason: fatal flaw in that conclusion only. H2 itself survives.
- **Fitting H4 thresholds (A's M5) on fresh verdict scores.** Dropped, because it puts benchmark data into selection (charter, 2026-11-01 directive) and spends scarce fresh items. It survives only with a separate split or regenerated items.
- **A's wording "every FP16-fidelity reading ranks the knapsack below s0le".** Corrected: C-0002 records that signed-drift H3 favours the knapsack at both targets (and wrongly at 5.357 GiB), and spectral S favours it at 5.155 GiB. [OBS:C-0002]
- **B's hypothesis 4 as a *new* claim.** It duplicates the existing C-0036 (does the six-task subset reproduce the eight-family contrasts). It is folded into a note on C-0036, not added.
- No fabrications were found by either review.

## 5. Ranked shortlist

1. **H1 byte recount (0 GPU-h).** This is a gate: if positive, every comparison is invalid.
2. **G-0141 and json_kv target-budget read (0 GPU-h).** It resolves the main conflict about B1–B3.
3. **H5 FP16-overlap counts (0 GPU-h if FP16 verdict outputs exist outside TREC, Banking77 and Clinic150).** First list `save/awq_table/*fp16*`.
4. **M4 L40S probe for H3 and H6 (about 4–8 GPU-h, estimated, four budgets).** It is the GPU measurement with the most discriminative power per GPU-hour, and both hypotheses yield benchmark-free metrics, as the 2026-12-03 directive requires. It needs a literature check first.
5. **B's crossed retrieval probe with a shared-prefix condition (cost unmeasured).** Its priority depends on item 2. Without that link it is mainly a 4.548 GiB thread.
6. **H2/H4 uniform sample.** It answers only the existence question with a positive result. Cost is likely tens to hundreds of GPU-h (G-0091). It is parked until the cost read and the revive_if condition are met.

## 6. Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0037","kind":"hypothesis","title":"Memory accounting differs between knapsack and search arms","statement":"The knapsack's wins at 5.155 and 5.762 GiB partly reflect extra bytes, because the knapsack and the search arms count scales, zero points, pruning masks or KV group rounding differently.","status":"hypothesized","evidence":[],"parents":["C-0011"],"predictions":["Recomputing bytes for every stored configuration with a single formula shows the knapsack's recomputed bytes exceeding its reported bytes, or exceeding s0le's recomputed bytes, by more than 0.5% of the budget at 5.155 and 5.762 GiB, or shows a change in budget eligibility."],"falsified_by":"Reported and recomputed bytes agree within 0.5% of the budget for every arm at both target budgets, with no change in eligibility.","source":"A"}
{"op":"add","id":"C-0038","kind":"hypothesis","title":"Small J-selected pool plus verdict variance","statement":"The roughly 1 macro-point oracle deficit of the five knapsack-independent arms at 5.155 and 5.762 GiB arises because five correlated J-selected configurations are a small draw under item and calibration variance, so a metric-free uniform sample of feasible configurations would contain configurations that tie or beat the knapsack.","status":"hypothesized","evidence":[],"parents":["C-0011"],"predictions":["In a metric-free uniform sample scored on held-out items, the knapsack lies inside the score distribution, the score spread exceeds the C-0023 paired noise floor, and verdict score shows no allocation-feature dependence beyond chance."],"falsified_by":"The knapsack exceeds the uniform-sample maximum with a positive paired lower bound at both target budgets, or the score spread is below the C-0023 paired noise floor.","source":"A"}
{"op":"add","id":"C-0039","kind":"hypothesis","title":"Low error inside the decision subspace","statement":"At 5.155 and 5.762 GiB, the knapsack has larger total final-hidden-state error than s0le but smaller error energy projected onto the subspace spanned by unembedding differences between the produced answer and its closest competitors, which would explain why full-vocabulary FP16-fidelity scores rank it below s0le.","status":"hypothesized","evidence":[],"parents":["C-0011","C-0002"],"predictions":["On matched prefixes with a common top-5 competitor set on synthetic prompts, the knapsack's in-subspace error energy is below s0le's and its orthogonal energy above at 5.155 and 5.762 GiB, with the in-subspace ordering reversed at 4.548 and 5.357 GiB."],"falsified_by":"In-subspace energy ranks the knapsack worse than s0le at both target budgets, or the in-subspace ordering disagrees with the archived knapsack-minus-s0le sign at three or more of the four budgets.","source":"A"}
{"op":"add","id":"C-0040","kind":"hypothesis","title":"Hinge precision thresholds in few modules","statement":"Benchmark damage from compression is a threshold function of precision in at most three specific modules, and J-search configurations at 5.155 and 5.762 GiB fall below at least one such threshold.","status":"hypothesized","evidence":[],"parents":["C-0011"],"predictions":["On a uniform sample scored on items kept separate from the prospective verdict, a piecewise model with at most three module-specific bit thresholds beats a linear model in mean W, K and V bits on held-out configurations, and J-pool arms violate a fitted threshold."],"falsified_by":"No piecewise model beats the linear model on held-out configurations, or J-pool arms satisfy every fitted threshold.","source":"A"}
{"op":"add","id":"C-0041","kind":"hypothesis","title":"Quantization corrects FP16 decision bias","statement":"Part of the knapsack's macro advantage over s0le at 5.155 and 5.762 GiB consists of items that FP16 itself gets wrong, because quantization noise weakens FP16 class-prior or recency biases in in-context decisions.","status":"hypothesized","evidence":[{"type":"log","ref":"knowledge/claims.jsonl#C-0008"}],"parents":["C-0011","C-0008"],"predictions":["Among items where knapsack and s0le disagree, the count of knapsack-only-correct items that FP16 gets wrong exceeds the corresponding count for s0le-only-correct items with a positive paired lower bound, in at least one task family other than TREC coarse."],"falsified_by":"In every task family other than TREC coarse, the FP16-wrong count among knapsack-only-correct items does not exceed that among s0le-only-correct items within the paired interval.","source":"A"}
{"op":"add","id":"C-0042","kind":"hypothesis","title":"Answer self-consistency under context shuffling","statement":"Benchmark-relevant compression damage is the loss of the model's own answer consistency under answer-preserving shuffles of demonstrations or documents, so a consistency score with no FP16 reference orders arms as the archived verdict does.","status":"hypothesized","evidence":[],"parents":["C-0011"],"predictions":["On synthetic answer-preserving shuffled prompts, correct-and-consistent rate orders knapsack above s0le at 5.155 and 5.762 GiB and below at 4.548 and 5.357 GiB, with the knapsack at or above FP16."],"falsified_by":"The consistency ordering disagrees with the archived knapsack-minus-s0le sign at two or more of four budgets, or every arm exceeds 0.98 consistency.","source":"A"}
{"op":"add","id":"C-0043","kind":"hypothesis","title":"Address collision between distinct keys","statement":"Compression of query or key representations makes two distinct keys retrieve the same physical record in long-context key-value retrieval, producing the other record's payload.","status":"hypothesized","evidence":[],"parents":["C-0011","C-0006"],"predictions":["On crossed synthetic records with counterbalanced positions, after payload exchange both queries' errors follow the same physical record, with a paired excess for the arm with worse json_kv exact match."],"falsified_by":"After payload exchange the error follows the payload rather than the record, or no collision excess exists at the tested budget.","source":"B"}
{"op":"add","id":"C-0044","kind":"hypothesis","title":"Obsolete value emitted after key update","statement":"Compression leaves key addressing intact but changes which occurrence supplies the value, so the model emits a superseded payload for an updated key.","status":"hypothesized","evidence":[],"parents":["C-0011"],"predictions":["Reversing the order of two payloads under one key makes the error follow whichever payload is now obsolete, while queries to an unchanged key remain correct."],"falsified_by":"A fixed preference for one payload across both orders, or equally poor accuracy on the unchanged key.","source":"B"}
{"op":"add","id":"C-0045","kind":"hypothesis","title":"Premature answer termination after correct prefix","statement":"Compression raises the stop-token logit above the required continuation after a correct prefix, producing proper-prefix answers that lose exact match.","status":"hypothesized","evidence":[],"parents":["C-0011","C-0006"],"predictions":["On identical records differing only in a required suffix, the excess losses of the worse arm under greedy decoding are proper prefixes of the gold answer where the recorded stop-token logit exceeds the required next token."],"falsified_by":"The upper confidence bound on the paired excess of proper-prefix stop errors is below the observed exact-match deficit.","source":"B"}
{"op":"update","id":"C-0036","status":"open","notes":"Iteration 14 S3: candidate B proposed panel composition as an explanation of apparent rank changes; it is tested by re-scoring identical archived outputs under eight-family and six-task weights with a jointly resampled interval, at 0 GPU-h."}
{"op":"update","id":"C-0011","status":"open","notes":"Iteration 14 S3 added competing hypotheses C-0037 to C-0045. A finite uniform sample can establish a winner only by a positive result; G-0091 forecast about 1% prevalence and about 300 A100-hours for an archive witness test."}
```

```refs-jsonl
{"id":"arXiv:2102.09690","title":"Calibrate Before Use: Improving Few-Shot Performance of Language Models"}
```

```threads
threads:
  - problem: C-0011
    key_hypothesis: C-0039
    key_solution: null
    why: "Decision-subspace error is the only live hypothesis that explains why full-vocabulary FP16-fidelity scores rank the knapsack wrongly at both target budgets, and it can be tested with a cheap L40S probe once the free byte recount clears memory accounting."
```

~~~brief
**What changed.** The open question of why no independent pool beats the knapsack now has nine concrete competing explanations, each with a test, instead of none.
**Question.** Is the knapsack's lead at 5.155 and 5.762 GiB caused by how candidates are generated, how they are selected, how memory is counted, or how the verdict is built?
**Result.** One model proposed six explanations: memory miscounting; too few candidates plus noise; compression error mattering only in the direction separating the answer from its nearest rivals; hard precision thresholds in a few modules; quantization correcting FP16's own mistakes; and answer stability under shuffled context. The other model proposed three retrieval failures (two keys confused, an outdated value returned, an answer stopped early) and a task-panel effect, which is the existing question C-0036.
**Why we think so.** Reasoning only. Facts come from archived observations, such as the knapsack scoring 0.789 against 0.680 for FP16 on TREC coarse. No literature check was done this session.
**What would prove it wrong.** Each hypothesis has its own falsifier. For example, equal recomputed memory kills miscounting.
**Disagreements.** The models disagree on whether the retrieval mechanisms matter at the target budgets, since archived per-task gains there are on TREC rather than json_kv. They also disagree on whether a uniform sample can settle existence; an earlier forecast put it at about 300 A100-hours.
**Next.** Free CPU checks: recount bytes, read json_kv results at the targets, and count wins on items FP16 gets wrong. Then a literature check and a logit probe of about 4–8 GPU-hours (estimated).
~~~

~~~research-md
# Mixed-precision search for long-context models — research overview
## Problem
We want one benchmark-free procedure to allocate weight precision, key and value cache precision, and pruning under a hard memory limit. Its locked choices must beat both a sensitivity-based knapsack and a preset grid on fresh items. On Qwen3-8B at 16K context, the archived knapsack beat the prose-fidelity search pick (s0le) by 0.87 macro points at 5.155 GiB and 1.06 at 5.762 GiB. It lost at 4.548 and 5.357 GiB. Success now means positive lower bounds at both targets on the "fresh six-task" verdict (json_kv, three KILT question-answering tasks, banking77, clinic150), with no significant loss on the historical panel. That is the PI's 2026-12-03 decision. C-0003 (the five-configuration ceiling) records that even the best archived independent choice falls 1.01 and 0.92 macro points short. The central open question is C-0011: does any knapsack-independent pool contain a feasible winner?
## What is established
Verified benchmark papers show that long-context suites have weakly correlated task categories, so changing the panel changes what the outcome covers. Verified calibration studies show sensitivity to calibration settings but do not establish an effect on our paired gap. A verified paper shows that output calibration corrects prompt-induced label bias in few-shot models; this does not yet show that quantization does so here. No audited experiment has established a project mechanism. E-0001 (fresh-item audit) ended inconclusive. Its inventory found zero fresh clusters for the LongBench-16K tasks, msmarco and TREC, and hundreds to thousands for the six fresh tasks.
## Current hypotheses
New this iteration, all reasoning only, for C-0011:
- C-0037 (memory miscounting between arms). Test: recount bytes with one formula, 0 GPU-hours.
- C-0038 (too few J-selected candidates plus noise). Test: a uniform sample, parked on cost; an earlier forecast was about 300 A100-hours.
- C-0039 (error inside the decision subspace: the knapsack's error is smaller in the direction separating the answer from its rivals). Test: an L40S logit probe at four budgets, about 4–8 GPU-hours (estimated).
- C-0040 (hard precision thresholds in a few modules). Needs a uniform sample scored on items kept separate from the verdict.
- C-0041 (quantization corrects FP16 mistakes). Test: count discordant wins on items FP16 gets wrong, from stored outputs.
- C-0042 (answer stability under shuffled context, with no FP16 reference). Read from the same probe as C-0039.
- C-0043, C-0044 and C-0045 (two keys confused, outdated value returned, answer stopped early). Test: a crossed synthetic retrieval probe. Their relevance at the target budgets is disputed, because archived target-budget gains are on TREC, not json_kv.

Earlier hypotheses remain open: fresh-item scarcity (C-0022), variance-limited power (C-0023), class-preference and ordering explanations of the TREC coarse gain (C-0024 to C-0026), RAG adjudication (C-0027, C-0028), calibration-draw (C-0032) and seed near-ties (C-0033). C-0034 (key precision predicts retrieval loss) must be restated as a derived metric or dropped.
## Tried and dropped
Reweightings of prose fidelity, margin probes, expected retrieval flips, and symbolic copy or label probes failed to give a better selector. Part swaps and knapsack-matched configurations are banned; the knapsack is a baseline only. The archive witness test was parked: about 1% forecast prevalence of winners at about 300 A100-hours. Format failure was closed because ordinary wrong answers dominate. Choosing a winner on the same fresh items inflates its score.
## Open questions and next step
The two models disagree on whether json_kv retrieval mechanisms matter at the target budgets. The cheapest check is to read stored per-task json_kv results at 5.155 and 5.762 GiB, at 0 GPU-hours. Next come the free byte recount and the FP16-overlap counts, then a literature check on decision-subspace and shuffle-consistency metrics. After that, a 4–8 GPU-hour L40S probe. We don't know yet whether any independent pool contains a winner.
~~~