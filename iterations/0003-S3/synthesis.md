The current item inventory cannot deliver the registered eight-family fresh verdict. E-0001 (the fresh-item and baseline-output audit) ended inconclusively because the 200-item grid-baseline outputs are missing at every budget. It did not establish the size of improvement the verdict could detect. [OBS:experiment/audit_codex.md] [OBS:process/directives.md] The most informative immediate check is to trace disputed exposures to the original prompts. Independent tests of search-seed stability, calibration sensitivity, and class-label decisions can proceed on previously exposed diagnostic items. [INFER]

## Convergent

Both candidates distinguish two questions. C-0014 (joint verdict sensitivity) asks what advantage can be detected against **both** baselines. C-0011 (candidate-pool feasibility) asks whether an independently generated pool contains a winning allocation at all. Failure to estimate the former supplies no evidence against the latter. [OBS:knowledge/claims.jsonl] [INFER]

On Qwen3-8B at 16K context, the archived knapsack baseline beat `s0le`, the configuration selected by search minimizing prose-fidelity loss \(J\), by **0.87 macro-score points** at 5.155 GiB and **1.06 points** at 5.762 GiB. The respective paired 95% intervals were [0.11, 1.60] and [0.38, 1.75]. These are archived configuration comparisons, with no independent search-seed replication reported. C-0003 (the five-configuration fixed-choice oracle) found that even choosing the best independent configuration with hindsight left deficits of 1.01 and 0.92 points at those budgets. A new selector confined to those five choices therefore cannot close the archived gaps. [OBS:knowledge/claims.jsonl]

C-0022 (fresh-item scarcity) remains hypothesized. The provisional inventory found zero fresh clusters for eight LongBench tasks, MS MARCO reranking, and both TREC question-classification tasks. PopQA has zero **verified** fresh clusters, with three demonstration exclusions disputed. Counts from the same inventory were 373 for JSON key-value retrieval, 792 for KILT Natural Questions, 756 for TriviaQA, 753 for HotpotQA, 2,375 for Banking77 and 2,392 for Clinic150. A cluster groups repeated appearances of the same query or source. One recovered cluster overturns a zero count, but one independent cluster still leaves the standard error inestimable. [OBS:process/directives.md] [OBS:experiment/audit_codex.md]

**Blocking PI decision on charter §7.** The eight-family fresh verdict is infeasible as written with the current material. Proposed interim wording: “Report a six-task diagnostic on verified fresh clusters after configurations and scoring weights are locked. Reserve the eight-family success claim for a fresh evaluation covering every required task, both baselines, both target budgets and the non-target loss checks.” Approval concerns the change in verdict scope. Independent diagnostic work can proceed now. Removing tasks changes the quantity being estimated: HELMET categories show low inter-category correlations, and LongBench includes behaviors such as summarization and code completion that the six surviving tasks do not cover. [INFER] [HELMET](https://arxiv.org/abs/2410.02694) [FACT:arXiv:2410.02694] [LongBench](https://arxiv.org/abs/2308.14508) [FACT:arXiv:2308.14508]

## Divergent

| Source | Mechanism and prior | Distinct prediction, falsifier, and implication |
|---|---|---|
| A | **Real exhaustion versus inferred exposure.** Prior exposure to every cluster in at least one required task is highly plausible given the eleven provisional zeros. Reconstruction error is moderately plausible for PopQA. Its frequency in LongBench is unknown. [OBS:experiment/audit_codex.md] | A direct witness for every cluster establishes exhaustion for that task. An original prompt contradicting an inferred exposure, followed by exclusion of every other exposure route, recovers a fresh cluster. Complete witnesses defeat the artifact explanation locally. A verified fresh cluster in every required task defeats the zero-coverage hypothesis. Missing logs settle neither question. The outcomes distinguish where to repair provenance and where to obtain new items. [INFER] |
| A | **Paired exchanges of wins and losses limit power.** C-0023 (variance-limited joint power) has medium prior plausibility. An exploratory simulation using residuals from HELMET-50 suggested about 1.7 macro points for 80% joint power. The primary grid comparison is missing. [OBS:process/directives.md] | With full coverage, the registered prediction is a required margin above 1.3 points for the median archived configuration supplying paired residuals, or a probability above 0.25 of declaring any non-target loss under a true tie. A margin at or below 1.0 point for every residual source **and** false-loss probability at or below 0.10 in the primary scenario falsify it. Intermediate outcomes remain open. The result would guide evaluation sample size. [OBS:knowledge/claims.jsonl] |
| B | **Repeated queries may make the archived advantage look more certain.** Medium prior at 5.155 GiB given the lower bound of 0.11 points. The nearest archive checks found repeated TREC queries and limited task-level significance. [OBS:knowledge/graveyard.jsonl] | Hold items, weights, tasks and point estimator fixed. If cluster resampling brings the lower bound through zero, the evidence for a positive gap weakens. Positive bounds at both targets defeat the proposed loss of significance. Separately report the six-task point estimate to describe the effect of changing coverage. [INFER] |
| A | **Independent configurations may fail on the same items.** Medium prior from the five-choice fixed oracle, which leaves item-wise complementarity unknown. [OBS:knowledge/claims.jsonl] | Give each historical item the best native score attained by any of the five configurations. A remaining deficit above zero macro points supports a shared shortfall at that target. Closing both full paired gaps defeats shared failures as a sufficient explanation. Also report points recovered specifically on knapsack-winning items. Complementary successes would identify behavioral diversity without providing a deployable selector. [INFER] |
| A | **A class preference can improve accuracy with unchanged question ordering.** C-0024 (constant class-pair log-odds offset) has medium prior for TREC coarse. The intact knapsack scored 0.789 versus 0.680 for half precision on the identity map. Valid but wrong labels occurred at comparable output lengths. Neither observation measures an offset. [OBS:knowledge/claims.jsonl] | Within each fixed label map, compare the same questions against half precision. The registered 90% intervals for change in pairwise ranking area and residual accuracy after cross-fitted offset correction must lie within ±0.02. The upper bound on the question-dependent shift ratio must be ≤0.10. A resolved violation rejects the offset, including when residual shifts depend on the question but preserve ordering. This identifies a decision property a benchmark-free metric would need to explain. [OBS:knowledge/claims.jsonl] [INFER] |
| B | **Calibration changes the relative performance of two fixed allocations.** Low-to-medium prior for C-0015 (sensitivity to the activation-aware weight quantization calibration draw). Verified studies report sensitivity in some settings and robustness in newer models. Neither measured this allocation pair. [Calibration sensitivity](https://arxiv.org/abs/2311.09755) [FACT:arXiv:2311.09755] [Modern-model robustness](https://arxiv.org/abs/2405.20835) [FACT:arXiv:2405.20835] | Use the same calibration sample for both intact procedures within each of three independent draws at each target. The proposed signal is a between-draw standard deviation of the paired gap ≥0.7 macro points and a sign reversal at one target. Below 0.3 points with consistent signs at both targets argues against it. Three draws provide a pilot estimate. Confirmation would motivate calibration replication in selection trials. [SPEC] |
| B | **Near-equal prose-fidelity values may leave search picks seed-dependent.** Low-to-medium prior. C-0009 (late search improvements) records 162 of 200 Qwen3 batches improving no incumbent and target picks arriving in rounds 149–174. C-0018 (whether late improvements fell below measurement noise despite large allocation moves) is parked and unmeasured. [OBS:knowledge/claims.jsonl] | Three new search seeds, each at 50 candidates × 200 rounds, should give target picks within repeat-measurement noise of the archived \(J\), separated from the archived pick by more than 0.3 within-budget allocation standard deviations, with a between-seed verdict range ≥1 macro point. Converged allocations or a range below 0.4 points count against the hypothesis. Confirmation would motivate work on repeatability among near-equal choices. [SPEC] |
| B | **Attention-key precision may govern long-context retrieval failures.** Low prior. The archive records a Qwen3 recall loss with increasing length, but only five independent judged allocations are available. Published long-context quantization losses vary by task and do not isolate key precision. [OBS:knowledge/claims.jsonl] [Long-context quantization study](https://arxiv.org/abs/2505.20276) [FACT:arXiv:2505.20276] | At fixed memory, mean key-cache bits should predict JSON and KILT retrieval scores more strongly than mean weight bits, positively at both targets. Lower-key-precision arms should lose more recall from 16K to 32K. Opposite resolved slopes count against the prediction. A flat slope with negligible precision variation is uninformative. A positive association would motivate a retrieval diagnosis, with causal attribution still open. [SPEC] |

## Conflicts

| Disagreement | Cheapest resolving action and cost |
|---|---|
| A prioritizes establishing exposure provenance. B prioritizes rescoring the gap and measuring unexplored candidate reach. These answer different questions. [OBS:candidates/A.md] [OBS:candidates/B.md] | Start with the three disputed PopQA prompts and count direct versus inferred exclusions for each LongBench task. In parallel, resample the archived paired scores with unchanged weights. Both cost **0 GPU-hours**. Neither estimates the prevalence of winning allocations. [INFER] |
| B predicts that clustering and task restriction together shrink the archived gap. A treats the reduced verdict as a different target. [OBS:candidates/A.md] [OBS:candidates/B.md] | Report the fixed-population cluster interval and the task-restricted mean separately at both budgets, at **0 GPU-hours**. Draw a shared TREC query once and carry its original weights into both TREC tasks. This identifies which change affects uncertainty and which changes the point estimate. [INFER] |
| A regards direct exposure tracing as the highest-return measurement. B gives that distinction among GPU measurements to a uniform pool. [OBS:candidates/A.md] [OBS:candidates/B.md] | Check the archive runtime and compute the draw count before considering a run, at **0 GPU-hours**. Even with perfect winner identification and independent draws, 32 configurations at 1% prevalence yield only a 27.5% chance of one winner per target. A 95% chance at one target takes 299 draws. The prevalence is a forecast, and these calculations exclude verdict uncertainty. [OBS:knowledge/graveyard.jsonl] [INFER] |

## Dropped

- **B’s generator-reach mechanism as a new ranked claim.** Search driven by \(J\) might never propose an allocation in a winning region. C-0004 (every judged pool was score-selected) already records the missing comparison. G-0091 (the unrun archive-witness test) already considered rare winners at roughly 1% prevalence and roughly 300 A100 GPU-hours. B supplies no new prediction distinguishing its mechanism from that forecast on a named observation. Fresh-item scarcity changes the available outcome measure, not the generator prediction. The revival condition is unmet. C-0011 stays open. Best-of-32 on the same fresh items also introduces selection optimism and cannot justify a charter pivot. [OBS:knowledge/claims.jsonl] [OBS:knowledge/graveyard.jsonl] [INFER]
- **B’s rare-event counter as a new search metric.** Counting synthetic copy, abstention and label-identity errors is mechanistically plausible, but B did not identify an outcome distinguishing it from the closed copy-selectivity and margin probes, G-0083 (withdrawn expected retrieval flips), or G-0079 (a symbolic score that explained the two target comparisons yet selected poorly more broadly). Matching the two archived rankings cannot validate adoption on the reused panel. **No new benchmark-free search metric survives review.** The offset test below preserves a metric-relevant hypothesis with a GPU proof of concept. A newly derived selection metric remains an unmet part of the PI’s request. [OBS:knowledge/graveyard.jsonl] [OBS:reviews/R2.md] [INFER]
- **Unsupported decision rules.** Drop the 0.5-point cutoff for a task-restricted gap, an unconditional null-slope falsifier with insufficient key-bit variation, and the assertion that late search improvements were below noise. Each goes beyond its evidence. No existing ledger claim changes to supported, refuted or killed. [OBS:reviews/R1.md] [OBS:reviews/R2.md] [INFER]

## Ranked shortlist and discrimination measurements

The columns distinguish the source of uncertainty. A dash means the mechanism makes no directional prediction for that measurement. Rank reflects the value of the next feasible measurement. [INFER]

| Rank and hypothesis | Exposure and paired-score audit | Historical item or logit diagnosis | Controlled replication and minimum GPU proof of concept |
|---|---|---|---|
| 1. Verdict coverage, then paired uncertainty | Complete witnesses establish a task obstruction. A verified recovery identifies an inventory error. Cluster-only rescoring tests the archived interval. | Pair exact prompts and scoring versions before measuring discordance. | After a one-item smoke test, replay the intact grid on a fixed set of exposed, matched HELMET prompts and measure paired score residuals. This tests replay usability. Full joint power requires full coverage and both baselines. [INFER] |
| 2. Search-seed instability | — | Estimate \(J\) repeatability on complete calibration documents and allocation spread at fixed memory. | Run one independent full-budget seed, lock the picks, and compare them with the archived search on exposed diagnostics. This tests whether allocation movement at near-equal \(J\) occurs. Three new seeds are required for B’s spread test. [SPEC] |
| 3. Common failures among five configurations | — | Compute full item-wise oracle gaps and recovery on knapsack-winning items at both targets. | Replay the five intact independent configurations on an exposed set containing shared and complementary failures. Check whether generated answers and gold-span log probabilities reproduce the inferred failure pattern. Newly generated allocations remain outside this test. [INFER] |
| 4. Class-label offset | — | Estimate the fixed-map offset, ranking change and question-dependent residual against half precision. | Replay intact models across several distinct exposed questions per class under the same mapping. Fit offsets on disjoint questions and test held-out flips. A single prompt only checks alignment. [INFER] |
| 5. Calibration sensitivity | — | Keep allocations, prompts and scorer fixed. | Use a shared new calibration draw for the intact baseline and the independently selected configuration, then compare their paired gap with the archived draw. The full pilot uses three matched draws at each target. Knapsack serves solely as the replicated comparator. [SPEC] |
| 6. Key-cache precision | — | Check within-budget variation and slopes using independent configurations only. | If there is measurable spread, replay the same exposed retrieval prompts with those intact configurations at 16K and 32K, checking recall, copied suffixes and gold-span log probabilities. Insufficient spread leaves the mechanism unresolved. [SPEC] |

**Single highest-return measurement:** the **0-GPU-hour source-to-prompt exposure trace** gives an identifiable answer without spending a fresh item. Its reach is local: resolving PopQA alone cannot restore the eight-family verdict. The first independent search measurement is the fixed-budget reseed, whose cost is unknown. Read archived wall times before committing any GPU experiment. Use a one-item smoke test, cap each experiment at 64 GPU-hours unless the PI approves more, and preserve per-task, per-budget scores, output types, generated tokens and logits. Use matched A100 or H200 hardware for benchmark comparisons. No GPU experiment ran in this synthesis. [OBS:CHARTER.md] [INFER]

## Knowledge updates

The new entries are C-0029 (inferred exposure), C-0030 (shared candidate failures), C-0031 (cluster-sensitive intervals), C-0032 (calibration-dependent gaps), C-0033 (search-seed instability), and C-0034 (key precision and retrieval). The thread map uses C-0011 for the search-method question because C-0018 is parked. C-0030 is a complementary archive diagnosis under that same open problem. Three other open problems retain their existing diagnostic hypotheses or have no ranked mechanism this iteration. [OBS:knowledge/claims.jsonl] [INFER]

```claims-jsonl
{"op":"add","id":"C-0029","kind":"hypothesis","title":"Inferred demonstrations hide fresh clusters","statement":"An inferred demonstration exposure incorrectly excludes at least one genuinely fresh cluster from a provisionally exhausted task.","status":"hypothesized","evidence":[{"type":"log","ref":"experiment/audit_codex.md"}],"parents":["C-0014"],"predictions":["At least one excluded cluster has an original prompt contradicting the inferred exposure and no other exposure after a complete trace."],"falsified_by":"Direct exposure witnesses for every excluded cluster in a task falsify the inventory-error explanation for that task.","source":"A"}
{"op":"add","id":"C-0030","kind":"hypothesis","title":"Independent candidates share item failures","statement":"Shared item failures among five archived independent Qwen3 configurations leave an eight-family deficit against knapsack even under item-wise hindsight selection.","status":"hypothesized","evidence":[{"type":"log","ref":"context/LEDGER.md"}],"parents":["C-0011"],"predictions":["The native-score item-wise oracle leaves a positive knapsack-minus-oracle gap in macro points at both 5.155 and 5.762 GiB."],"falsified_by":"An item-wise oracle that closes the full paired gap at both targets rules out shared failures as a sufficient explanation of both archived deficits.","source":"A"}
{"op":"add","id":"C-0031","kind":"hypothesis","title":"Repeated queries narrow archived intervals","statement":"Dependence among repeated queries makes the archived confidence interval for the knapsack advantage over the prose-search pick too narrow at 5.155 GiB.","status":"hypothesized","evidence":[{"type":"log","ref":"context/LEDGER.md"}],"parents":["C-0014"],"predictions":["With identical task weights and point estimate, the cluster-resampled 95% interval includes zero at 5.155 GiB."],"falsified_by":"Positive cluster-resampled lower bounds at both target budgets defeat the prediction that clustering removes significance at the lower target.","source":"B"}
{"op":"add","id":"C-0032","kind":"hypothesis","title":"Calibration draw changes paired advantage","statement":"Changing the activation-aware weight quantization calibration sample for otherwise fixed procedures can reverse the archived knapsack advantage over the prose-search configuration.","status":"hypothesized","evidence":[],"parents":["C-0015"],"predictions":["Across three matched draws per target, the paired gap has a standard deviation of at least 0.7 macro points and changes sign at one or both targets."],"falsified_by":"Across three draws at each target, standard deviations below 0.3 macro points with stable signs at both targets count against draw sensitivity of the proposed size.","source":"B"}
{"op":"add","id":"C-0033","kind":"hypothesis","title":"Search seeds select distinct near-ties","statement":"At fixed search budget, seed variation selects materially different Qwen3 allocations with indistinguishable prose-fidelity scores and different benchmark performance.","status":"hypothesized","evidence":[{"type":"log","ref":"context/LEDGER.md"}],"parents":["C-0011"],"predictions":["Across three new full-budget seeds, target picks remain within measured prose-score repeatability of the archive, move more than 0.3 within-budget allocation standard deviations from the archived pick, and span at least 1 macro point in verdict score."],"falsified_by":"Convergence to the same allocations or a between-seed score range below 0.4 macro points defeats the proposed non-convergence signature.","source":"B"}
{"op":"add","id":"C-0034","kind":"hypothesis","title":"Key precision predicts retrieval loss","statement":"Among independent intact configurations at equal memory, lower attention-key precision predicts greater loss in long-context retrieval.","status":"hypothesized","evidence":[{"type":"log","ref":"context/PROJECT_recent.md"}],"parents":["C-0016"],"predictions":["At both targets mean key bits have a positive retrieval-score slope and predict scores better than mean weight bits, and the lower-key-precision arms lose more recall from 16K to 32K."],"falsified_by":"With adequate within-budget key-bit variation, resolved opposite slope signs at the two targets contradict the proposed common direction.","source":"B"}
```

```refs-jsonl
{"id":"arXiv:2410.02694","title":"HELMET: How to Evaluate Long-Context Language Models Effectively and Thoroughly"}
{"id":"arXiv:2308.14508","title":"LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding"}
{"id":"arXiv:2311.09755","title":"On the Impact of Calibration Data in Post-training Quantization and Pruning"}
{"id":"arXiv:2405.20835","title":"Outliers and Calibration Sets have Diminishing Effect on Quantization of Modern LLMs"}
{"id":"arXiv:2505.20276","title":"Does quantization affect models' performance on long-context tasks?"}
```

```matrix-csv
arXiv:2410.02694,"HELMET: How to Evaluate Long-Context Language Models Effectively and Thoroughly","Long-context evaluation","Task categories sample distinct applications","Categories can rank models differently","Multi-model benchmark study","A subset omits behaviors","Six fresh tasks change verdict coverage"
arXiv:2308.14508,"LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding","Multitask long-context evaluation","Distinct tasks evaluate distinct capabilities","Coverage includes summarization and code completion","Benchmark construction and model evaluation","Dropping tasks removes capabilities from evaluation","Exhausted LongBench tasks matter to the registered verdict"
arXiv:2311.09755,"On the Impact of Calibration Data in Post-training Quantization and Pruning","Post-training model compression","Calibration samples determine measured activations","Calibration variation can change performance","Empirical comparison","Relative sensitivity of two fixed allocations is unknown","Motivates paired calibration draws"
arXiv:2405.20835,"Outliers and Calibration Sets have Diminishing Effect on Quantization of Modern LLMs","Post-training quantization","Model families differ in activation outliers","Some newer models resist calibration variation","Multi-model empirical comparison","Robustness depends on model","Lowers confidence in a large calibration effect"
arXiv:2505.20276,"Does quantization affect models' performance on long-context tasks?","Long inputs and long outputs","Effects vary by model and task","Compression can impair long-context performance","Multi-model quantization evaluation","Comparison does not isolate attention keys","Motivates task-specific measurements only"
```

```threads
threads:
  - problem: C-0011
    key_hypothesis: C-0033
    key_solution: null
    why: "Repeating the fixed-budget search directly tests whether its independent candidate choices are reproducible."
  - problem: C-0014
    key_hypothesis: C-0022
    key_solution: null
    why: "A required task with no fresh cluster prevents the registered comparison at any effect size."
  - problem: C-0015
    key_hypothesis: C-0032
    key_solution: null
    why: "Matched calibration draws isolate changes in the paired gap at fixed allocations."
  - problem: C-0016
    key_hypothesis: C-0034
    key_solution: null
    why: "The key-precision account predicts which retrieval outcomes should deteriorate across intact allocations."
  - problem: C-0019
    key_hypothesis: null
    key_solution: null
    why: "The output-failure inventory remains descriptive because the proposed event counter did not survive review."
  - problem: C-0020
    key_hypothesis: C-0024
    key_solution: null
    why: "Held-out label-pair log odds can distinguish constant preference from changes in question discrimination."
  - problem: C-0021
    key_hypothesis: C-0027
    key_solution: null
    why: "The existing blinded entity-correctness hypothesis remains the direct test of whether the archived retrieval-answer advantage survives adjudication."
```

~~~brief
**What changed.** The inventory identifies six tasks for a possible diagnostic, while the registered eight-family fresh verdict is infeasible with the current material.

**Question.** Why did the knapsack baseline, which assigns precision using layer sensitivities under a memory limit, beat the configuration selected by minimizing average prose distortion? Its archived leads were 0.87 and 1.06 macro-score points at 5.155 and 5.762 GiB.

**Result.** A blocking principal-investigator decision is needed on charter section 7. Proposed interim wording permits a six-task diagnostic after picks are locked. Success still requires fresh coverage across eight families and comparison with both knapsack and grid, the baseline that searches a preset grid of choices. HELMET is a long-context evaluation suite. Fresh clusters are distinct queries or source texts unseen in prior evaluation, diagnosis or calibration.

**Why we think so.** The inventory is provisional. The audit failed, and grid outputs for the 200-item HELMET evaluation are missing at every budget. Search instability, calibration sensitivity and class-label shifts are explanations based on reasoning only.

**What would prove it wrong.** Verified fresh clusters in every required task would overturn the exhaustion account. We still need enough independent items and paired baseline outputs to measure sensitivity.

**Disagreements.** One model prioritized tracing exposure. The other prioritized sampling new allocations. A small sample would usually miss a winner if only one allocation in a hundred wins.

**Next.** Trace three disputed PopQA exposures and rescore archived intervals for zero GPU-hours. Independently cost a search reseed from archived job times.
~~~

~~~research-md
# Mixed-precision search for long-context models — research overview

## Problem

We want one benchmark-free procedure to allocate weight precision, key and value cache precision, and pruning under a hard memory limit. Its locked choices must beat both a sensitivity-based knapsack and a preset grid on fresh items. On Qwen3-8B at 16K context, the archived knapsack beat the prose-fidelity search pick by 0.87 macro points at 5.155 GiB and 1.06 at 5.762 GiB. The registered test requires simultaneous positive lower bounds at both targets and no significant loss at the other eight budgets.

C-0003 (the five-configuration fixed-choice ceiling) records that even the best archived independent choice fell short by 1.01 and 0.92 macro points. We do not know whether a different independently generated pool contains a winner.

## What is established

Verified benchmark papers establish that HELMET, a long-context evaluation suite, has categories with low inter-category correlations, and that LongBench covers distinct capabilities including summarization and code completion (arXiv:2410.02694 and arXiv:2308.14508). A six-task comparison changes the coverage of the outcome.

Verified calibration studies report both substantial sensitivity and robustness across model settings (arXiv:2311.09755 and arXiv:2405.20835). Neither establishes a calibration effect on our paired gap. A verified long-context study reports task-dependent quantization losses but does not isolate attention-key precision (arXiv:2505.20276).

No audited experiment established a new project mechanism. E-0001 (fresh-item and baseline-output audit) ended inconclusively. Its provisional inventory found eleven tasks with zero fresh clusters and a twelfth, PopQA, with three disputed exclusions. The required 200-item HELMET grid outputs are missing at all ten budgets.

## Current hypotheses

- C-0022 (genuine exhaustion) and C-0029 (incorrectly inferred exposure) can both be true in different tasks. Trace every excluded query or source to an observed prompt. Recovering one cluster corrects a zero count but leaves its standard error inestimable.
- C-0023 (variance-limited joint power) requires full fresh coverage and paired outputs. C-0031 (query dependence narrows archived intervals) can be tested immediately by cluster resampling with task weights fixed.
- C-0030 (shared failures among five choices) predicts a residual gap even when hindsight may choose separately for each historical item. C-0033 (seed-dependent near-ties) predicts that independent full-budget searches choose different allocations with similar prose scores but different verdicts.
- C-0032 (calibration-dependent paired gap) predicts a sign reversal across matched calibration draws. C-0034 (attention-key precision predicts retrieval loss) requires meaningful precision variation among independent allocations before a null result is interpretable.
- C-0024 (constant class preference), C-0025 (improved question ordering), and C-0026 (question-dependent shifts preserving ordering) remain competing explanations for a coarse classification gain. Fit label offsets on separate questions and test held-out decisions and residual logits. C-0012 (errors follow label names) remains hypothesized in the ledger, though archived renamings favor errors following the class.
- C-0027 (more correct retrieved entities) and C-0028 (alias-scoring artifact) remain unresolved. Blinded adjudication including scorer ties is their existing diagnostic. No new GPU thread is proposed for that question.

These mechanisms remain hypotheses. The proposed search and calibration comparisons have not run.

## Tried and dropped

Reweightings of prose fidelity, margin probes, expected retrieval flips, and symbolic copy or label probes failed to establish a generally better selector. The proposed event counter supplies no distinguishing prediction. A uniform best-of-32 search also lacks a new mechanism that would reopen the earlier rare-winner study. Choosing a winner on the same fresh items would inflate its apparent score.

## Open questions and next step

The principal investigator must decide whether section 7 permits a separately reported six-task diagnostic while reserving success for a full eight-family evaluation. The cheapest immediate check is to trace the three disputed PopQA exclusions and verify direct witnesses for exhausted tasks, at zero GPU-hours. In parallel, compute the historical item-wise ceiling, resample the fixed-population contrast, and cost a full independent search seed. Preserve per-task and per-budget results, generated tokens and logits. A new benchmark-free search metric and the detectable joint margin both remain open.
~~~