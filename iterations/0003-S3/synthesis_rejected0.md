The archived results show a knapsack advantage at two memory budgets. They leave two questions open: why the available search candidates lose, and whether a fresh evaluation could certify a better candidate. [OBS:knowledge/claims.jsonl] Missing grid-baseline outputs make the registered power calculation inconclusive. The reported shortage of fresh items is a separate, provisional finding. [OBS:experiment/audit_codex.md] The cheapest discriminating measurement is to trace disputed item exclusions to the original prompts. Calibration and search-seed experiments can proceed independently on previously exposed diagnostic items. [INFER]

## 1. Convergent

**The historical effect is worth explaining.** C-0001 (the archived equal-memory comparison) records one evaluation per configuration of Qwen3-8B at 16K context. Against `s0le`, the configuration selected by the prose-fidelity objective \(J\), knapsack gained 0.87 eight-family macro-score points at 5.155 GiB and 1.06 points at 5.762 GiB. The paired 95% confidence intervals were [0.11, 1.60] and [0.38, 1.75] points, respectively. C-0003 (the best fixed choice among five independently produced configurations) records deficits of 1.01 and 0.92 points against knapsack in its archive comparison. These are two recorded comparisons with different purposes. Neither measures the best allocation in the feasible space. [OBS:knowledge/claims.jsonl]

**The prospective verdict has two distinct dependencies.** C-0014 (the detectable improvement against both grid and knapsack) requires simultaneous positive lower bounds at both target budgets and no significant loss at the other eight budgets. E-0001 (the fresh-item and baseline-output audit) found no HELMET-200 grid verdict at any of the ten budgets. Its registered outcome is inconclusive. The exploratory estimate of roughly 1.7 macro points for 80% joint power used residuals from the smaller HELMET-50 evaluation. [OBS:process/directives.md] C-0023 (variance-limited joint power) therefore remains hypothesized. [INFER]

**Freshness depends on independent source items.** C-0022 (exhaustion of at least one required task) has provisional support. The single inventory reported zero fresh clusters for eight LongBench tasks, MS MARCO reranking, and coarse and fine TREC question classification. PopQA had zero *verified* fresh clusters, with three disputed demonstration exclusions. The six positive counts were 373 for JSON key-value retrieval, 792 for KILT Natural Questions, 756 for KILT TriviaQA, 753 for KILT HotpotQA, 2,375 for Banking77 and 2,392 for Clinic150. The inventory failed formal audit. [OBS:process/directives.md] [OBS:experiment/audit_codex.md]

A six-task score answers a narrower question. HELMET found low correlations across application categories, and LongBench includes behaviors such as summarization and code completion that the six tasks omit. [FACT:arXiv:2410.02694] [FACT:arXiv:2308.14508] [HELMET: How to Evaluate Long-Context Language Models Effectively and Thoroughly](https://arxiv.org/abs/2410.02694) · [LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding](https://arxiv.org/abs/2308.14508)

## 2. Divergent

Each row gives a measurement on which the proposed mechanism makes a prediction. Other measurements are unconstrained unless the row says otherwise. Priors are qualitative judgments. Several mechanisms can operate together. [INFER]

| Source and mechanism | Discriminating measurement and prediction | Falsifier, prior and implication |
|---|---|---|
| A. Prior use exhausted a required task, or reconstruction falsely marked items as seen. | Trace each source cluster to an actual archived prompt or exposure manifest. Genuine exhaustion predicts a witness for every cluster in at least one task. An artifact predicts an original prompt contradicting an inferred exposure **and** a complete search ruling out every other exposure for that cluster. [OBS:experiment/audit_codex.md] [INFER] | A verified fresh cluster overturns that task’s zero count. Every required task needs one to falsify the project-wide exhaustion claim. One cluster still leaves the standard error inestimable. Exhaustion has high prior plausibility; reconstruction error has medium plausibility for PopQA. The outcomes distinguish acquiring new items from repairing the inventory. [OBS:process/directives.md] [INFER] |
| A. Paired correctness changes make the joint verdict noisy even with coverage. | For each archived configuration supplying paired score fluctuations, simulate the registered comparison. The prediction is a median margin above 1.3 macro points for 80% power, or a probability above 0.25 of at least one significant non-target loss under a tie. Draw a shared TREC query once across both tasks. [OBS:knowledge/claims.jsonl] [OBS:process/directives.md] | A margin at or below 1.0 point for every source configuration and a false-loss probability at or below 0.10 in the primary scenario falsify the prediction. Intermediate outcomes remain unresolved. Medium prior; the result would guide independent-item requirements. [OBS:knowledge/claims.jsonl] [INFER] |
| A. Five existing configurations share item-level failures. | Choose the highest native score among the five configurations separately for each historical item, then recompute the paired eight-family score. Report the remaining deficit in macro points at each target and recovery specifically on knapsack-winning items. [INFER] | Closing both fixed-choice deficits falsifies shared failures as a sufficient explanation of those deficits. A residual deficit quantifies losses even hindsight cannot recover. “Little recovery” has no agreed numerical margin. Medium prior; this diagnoses behavioral coverage of the five configurations only. [INFER] |
| A. A constant class preference explains the coarse TREC gain. | C-0024 (a constant shift in label-pair log odds) compares intact knapsack with 16-bit floating point, FP16, on the same questions under each fixed label map. The archived accuracy was 0.789 versus 0.680 on the identity map, and wrong generations often remained valid labels of comparable length. [OBS:CHARTER.md] | The registered 90% intervals for change in pairwise ranking area and residual accuracy after cross-fitted offsets must lie within ±0.02, and the upper bound on the question-dependent shift ratio must be ≤0.10. A resolved breach rejects the mechanism, even with preserved ranking. Medium prior; the result distinguishes class preference from improved discrimination. [OBS:knowledge/claims.jsonl] |
| B. Repeated questions make the archived interval too narrow. | Preserve all tasks, original weights and the paired point estimate. Change only the resampling unit to the shared query cluster. The prediction is a 95% interval crossing zero at 5.155 GiB. Separately report the six-task mean and each family’s contribution. [INFER] | A positive clustered lower bound at 5.155 GiB rejects the proposed loss of significance there. Medium prior because 200 TREC rows contained only 175 or 152 distinct prompt hashes in the archived checks. This tests historical uncertainty independently of task coverage. [OBS:knowledge/graveyard.jsonl] [INFER] |
| B. Activation-aware weight quantization (AWQ) calibration changes the allocation contrast. | For C-0015 (sensitivity to calibration draws), use three independent draws, sharing each draw between intact knapsack and `s0le` at both targets. The prediction is a between-draw standard deviation of at least 0.7 macro points in the paired gap and a sign reversal at one or both targets. [SPEC] | A standard deviation below 0.3 points at both targets with the same sign throughout rejects the proposed large sensitivity in this diagnostic. Low-to-medium prior; three draws provide a pilot estimate. A positive result would make draw replication important for comparisons. [INFER] |
| B. Search seeds select materially different allocations with nearly equal \(J\). | Repeat stage two with three new seeds, the same objective, and 50 proposals per batch for 200 batches. Compare each locked pick with `s0le` relative to repeat-measurement noise in \(J\) and allocation variation among feasible candidates near the same budget. B predicts a distance above 0.3 such standard deviations and a score range of at least 1 macro point among seeds. [SPEC] | Converged allocations or a score range below 0.4 points oppose the mechanism. Low-to-medium prior. C-0009 (late search improvements) records 162 of 200 Qwen3 batches without an improvement. C-0018 (large allocation moves for gains below noise) remains a parked question. The result would distinguish unstable selection from a consistently misdirected objective. [OBS:knowledge/claims.jsonl] [INFER] |
| B. Attention-key cache precision affects long-context retrieval. | Among the five independent configurations, check variation in mean key bits at each fixed budget before fitting a slope. Key bits should predict JSON retrieval and KILT scores better than mean weight bits, positively at both targets. Lower-key-precision configurations should also lose more recall as context grows to 32K. [SPEC] | Opposite slopes, or sufficiently precise near-zero slopes with adequate variation, oppose the prediction. Little variation leaves it untested. Low prior; the historical length effect does not isolate keys. The result would motivate investigation of length-dependent retrieval damage. [OBS:knowledge/claims.jsonl] [INFER] |

The calibration literature supports testing both outcomes. One study found substantial calibration-dependent variation across compression settings; another found greater robustness in several newer models. Neither measures the paired Qwen3 allocation contrast. [FACT:arXiv:2311.09755] [FACT:arXiv:2405.20835] [On the Impact of Calibration Data in Post-training Quantization and Pruning](https://arxiv.org/abs/2311.09755) · [Outliers and Calibration Sets have Diminishing Effect on Quantization of Modern LLMs](https://arxiv.org/abs/2405.20835)

A long-context quantization study found task-, method- and model-dependent degradation. It provides context for the cache hypothesis without identifying attention-key precision as the cause. [FACT:arXiv:2505.20276] [Does quantization affect models' performance on long-context tasks?](https://arxiv.org/abs/2505.20276)

## 3. Conflicts

| Disagreement | Cheapest resolving action and cost |
|---|---|
| A treats exposure as provisional; B treats it as sufficient to replace the verdict. | Trace the three PopQA exclusions first, then count direct witnesses versus reconstructions in each nominally empty task. Cost is 0 GPU-hours. Missing records leave identity unresolved. Even complete witnesses for one task would establish a coverage obstruction without determining which replacement the PI prefers. [INFER] |
| A favors provenance as the first measurement; B favors rescoring and a uniform allocation sample. | The provenance trace and fixed-weight clustered rescore both use stored data at 0 GPU-hours. They answer independent questions. For the sampling proposal, the cheapest check is arithmetic: at an assumed 1% winner prevalence, 32 independent draws miss all winners with probability \(0.99^{32}\approx72.5\%\) per target. The prevalence is a forecast. No GPU run is needed to identify that limitation. [OBS:context/LEDGER.md] [INFER] |
| A emphasizes shared failures inside the existing pool; B emphasizes unvisited allocations outside it. | Compute the item-wise ceiling at 0 GPU-hours. It can resolve the within-pool question. Neither outcome estimates winner prevalence outside the pool. The cost of a decisive outside-pool comparison remains unknown. [INFER] |

**Decision for the PI.** Proposed interim wording: “Report a separately named six-task diagnostic on locked configurations. Retain the eight-family primary endpoint. If a required family cannot supply independent fresh items, record the primary endpoint as unavailable pending a PI decision on replacement items or a revised endpoint.” This permits diagnostic work without changing the historical meaning of a charter win. [INFER]

## 4. Dropped

- **A/B — A supported or refuted verdict claim.** The audit failed, the grid archive is incomplete, and recovering one fresh cluster cannot estimate a task’s standard error. No status promotion follows. [OBS:experiment/audit_codex.md] [OBS:process/directives.md]
- **B — Jointly changing clustering and task composition as a test of inflation.** The former changes uncertainty and the latter can change the mean. The proposed 0.5-point cutoff had no independent justification. [INFER]
- **B — Uniform best-of-32 as a feasibility or pivot test.** G-0091 (the previously shelved attainable-headroom witness test) has no demonstrated revival condition. Selecting and judging the winner on the same items also biases its score upward. C-0011 (whether a feasible independent pool can beat both baselines) stays open. [OBS:knowledge/graveyard.jsonl] [INFER]
- **B — A synthetic copy, abstention and answer-identity probe as a new selector.** The motivating observations survive: matching first-token decisions can yield different final answers, copying can fail at a suffix, and generations can abstain. G-0083 (expected retrieval flips), G-0079 (symbolic scoring against the demonstration majority), and the closed copy-selectivity and margin probes already tested adjacent predictions. No different predicted output on a named comparison establishes revival. Correctly ordering two familiar configurations would be insufficient for adoption. [OBS:CHARTER.md] [OBS:knowledge/graveyard.jsonl] [INFER]
- **A — An item-wise oracle as a deployment rule; B — a flat slope as unconditional cache falsification.** The oracle uses verdict labels. A slope across nearly identical key allocations carries little information. Both survive only in the restricted diagnostic forms above. No fabrication was identified. [OBS:reviews/R1.md] [OBS:reviews/R2.md]

## 5. Ranked shortlist

1. **Verdict coverage and uncertainty.** The single highest-priority measurement is the source-to-prompt trace, beginning with PopQA, at **0 GPU-hours**. It can recover a particular item or establish an obstruction for a whole task. Run the separate fixed-weight clustered rescore alongside it. A one-item grid replay checks prompt, scoring and output alignment only. [INFER]
2. **Calibration variability.** The most informative surviving GPU pilot changes one source of randomness while holding each allocation fixed. Start with one exposed prompt, then use two configurations × two targets × three shared draws, giving 12 configuration–budget–draw evaluations. Knapsack serves as an unchanged allocation comparator throughout. [INFER]
3. **Metric mechanism.** Replay one exposed coarse TREC prompt to verify terminated-label tokens and logits, then compare knapsack and FP16 on 175 questions under four maps at each target. Require at least 95% agreement between greedy and constrained predictions before attributing the generated accuracy gain to label scores. [OBS:knowledge/claims.jsonl]
4. **Search behavior.** Compute the five-configuration item-wise ceiling on CPU. Independently, one equal-budget reseed tests replayability and yields a first locked pick; the proposed three reseeds are needed for the spread comparison. Five differently scored archived configurations are evidence about the old pool, not repeat runs of the same search. [INFER]
5. **Cache precision.** Check within-budget key-bit variation and fit the archival regression at 0 GPU-hours. A one-item retrieval replay can verify score and gold-span alignment if the archive has sufficient variation. [INFER]

GPU-hours for the replay and reseed designs are unverified. Time a one-item smoke run and obtain a representative A100 verdict runtime before committing a study under the 64 GPU-hour per-experiment limit. Diagnostic runs can use exposed items. Preserve exact prompt pairing, native task scores, budgets, generated tokens, output types, and label or gold-span log probabilities. No new experiment ran in this synthesis. [OBS:CHARTER.md] [INFER]

## 6. Knowledge updates

```claims-jsonl
{"op":"update","id":"C-0014","status":"open","notes":"The fresh-item and baseline audit is inconclusive because HELMET-200 grid verdicts are absent at all ten budgets. The six-task diagnostic has a different target population."}
{"op":"update","id":"C-0022","status":"hypothesized","notes":"The provisional inventory reports eleven zero-count tasks plus PopQA with zero verified fresh clusters. Three PopQA demonstration exclusions lack direct prompt provenance."}
{"op":"update","id":"C-0023","status":"hypothesized","notes":"The exploratory HELMET-50 simulation suggested about 1.7 macro points for 80 percent joint power. The primary HELMET-200 margin remains unknown."}
{"op":"add","id":"C-0029","kind":"hypothesis","title":"Reconstructed demonstrations falsely exclude fresh items","statement":"At least one of three disputed PopQA clusters was excluded through an inferred demonstration that never exposed the item.","status":"hypothesized","evidence":[{"type":"log","ref":"experiment/audit_codex.md"}],"parents":["C-0014","C-0022"],"predictions":["An original prompt contradicts an inferred exposure and an exhaustive search verifies at least one previously excluded cluster as fresh."],"falsified_by":"Direct exposure records for all three disputed clusters reject false exclusion for those clusters.","source":"A"}
{"op":"add","id":"C-0030","kind":"hypothesis","title":"Independent candidates share target-budget failures","statement":"Overlapping failures among the five archived independent configurations leave an eight-family score deficit against knapsack even when the best configuration is chosen separately for each item.","status":"hypothesized","evidence":[{"type":"log","ref":"CHARTER.md"}],"parents":["C-0011","C-0003"],"predictions":["At least one target retains a strictly positive knapsack-minus-oracle deficit in macro-score points under the original family weights."],"falsified_by":"The item-wise oracle matches or exceeds knapsack at both target budgets.","source":"A"}
{"op":"add","id":"C-0031","kind":"hypothesis","title":"Shared queries widen archived uncertainty","statement":"Dependence among repeated queries makes the archived interval for the knapsack advantage over the search-selected comparator too narrow at 5.155 GiB.","status":"hypothesized","evidence":[{"type":"log","ref":"knowledge/graveyard.jsonl"}],"parents":["C-0014","C-0001"],"predictions":["A paired 95 percent interval resampling shared query clusters includes zero at 5.155 GiB with tasks, weights and point estimate held fixed."],"falsified_by":"The fixed-weight clustered 95 percent lower bound remains above zero at 5.155 GiB.","source":"B"}
{"op":"add","id":"C-0032","kind":"hypothesis","title":"Calibration draws change the paired advantage","statement":"Changing the shared activation-aware weight quantization calibration draw materially changes the paired score difference between fixed knapsack and search-selected allocations.","status":"hypothesized","evidence":[],"parents":["C-0015"],"predictions":["Across three independent shared draws the standard deviation reaches 0.7 macro points and the paired contrast reverses sign at one or both targets."],"falsified_by":"The standard deviation stays below 0.3 macro points at both targets and every draw preserves the sign at each target.","source":"B"}
{"op":"add","id":"C-0033","kind":"hypothesis","title":"Search seeds select different near-tied allocations","statement":"At fixed search budget, seed variation selects distinct allocations with indistinguishable prose-fidelity scores and materially different diagnostic verdicts.","status":"hypothesized","evidence":[{"type":"log","ref":"CHARTER.md"}],"parents":["C-0011","C-0018"],"predictions":["Three reseeded searches produce target picks within objective replay noise, more than 0.3 local allocation standard deviations from the archived pick, with a diagnostic range of at least 1 macro point."],"falsified_by":"Reseeded picks converge in allocation or their diagnostic score range stays below 0.4 macro points.","source":"B"}
{"op":"add","id":"C-0034","kind":"hypothesis","title":"Attention-key precision predicts retrieval losses","statement":"At equal memory, lower attention-key cache precision among independent allocations predicts worse retrieval and greater recall loss with increasing context length.","status":"hypothesized","evidence":[{"type":"log","ref":"CHARTER.md"}],"parents":["C-0011","C-0017"],"predictions":["With adequate independent variation, key precision predicts retrieval better than mean weight precision and has positive slopes at both target budgets."],"falsified_by":"With adequate precision variation, resolved opposite slope signs at the two targets reject the common positive relationship.","source":"B"}
```

```refs-jsonl
{"id":"arXiv:2410.02694","title":"HELMET: How to Evaluate Long-Context Language Models Effectively and Thoroughly"}
{"id":"arXiv:2308.14508","title":"LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding"}
{"id":"arXiv:2311.09755","title":"On the Impact of Calibration Data in Post-training Quantization and Pruning"}
{"id":"arXiv:2405.20835","title":"Outliers and Calibration Sets have Diminishing Effect on Quantization of Modern LLMs"}
{"id":"arXiv:2505.20276","title":"Does quantization affect models' performance on long-context tasks?"}
```

```matrix-csv
arXiv:2410.02694,"HELMET: How to Evaluate Long-Context Language Models Effectively and Thoroughly","Long-context evaluation","Task categories represent different applications","Weak category correlations limit substitution","Multi-model benchmark","A subset can omit distinct behavior","A six-task score changes coverage"
arXiv:2308.14508,"LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding","Multitask long-context evaluation","Native task scores capture distinct behaviors","Task diversity exposes different capabilities","Benchmark evaluation","Removing tasks removes behavioral coverage","Summarization and code completion lack direct replacements"
arXiv:2311.09755,"On the Impact of Calibration Data in Post-training Quantization and Pruning","Post-training compression","Calibration samples determine activation measurements","Calibration choice changes downstream performance","Comparative experiments","Effects depend on compression setting","Motivates matched-draw comparison"
arXiv:2405.20835,"Outliers and Calibration Sets have Diminishing Effect on Quantization of Modern LLMs","Calibration across model generations","Activation outlier sensitivity varies by model","Several modern models tolerate calibration changes","Comparative experiments","Robustness varies across architectures","Small paired draw effects remain plausible"
arXiv:2505.20276,"Does quantization affect models' performance on long-context tasks?","Long-input and long-output tasks","Quantization settings differ by model and method","Performance loss depends on task and quantization","Comparative experiments","Does not isolate key-cache precision","Supports testing task dependence only"
```

~~~brief
**What changed.** We separated three possible sources of the apparent search failure: missing evaluation coverage, variability in compressed models, and overlapping mistakes among the configurations already tried.

**Question.** Why does knapsack beat the search-selected configuration at two equal-memory targets, and could the project certify a better choice?

**Result.** E-0001 (the fresh-item and baseline-output audit) could not estimate the required improvement because all ten memory budgets lack the grid baseline on the 200-item HELMET evaluation. Eleven tasks provisionally have no fresh clusters. PopQA has zero verified fresh clusters, with three disputed exclusions.

**Why we think so.** The missing outputs are documented. The inventory failed formal audit. The explanations involving calibration, search seeds, cache precision and shared errors are reasoning from archived observations. None has passed an audited experiment.

**What would prove it wrong.** An original prompt contradicting an inferred exposure, plus a complete check for other exposure, would recover a cluster. One recovered cluster overturns a zero count but still leaves uncertainty inestimable. Complementary successes that close both target deficits would reject shared failures as a sufficient explanation.

**Disagreements.** One model prioritized tracing item provenance. The other prioritized rescoring and sampling allocations. A small sample on six tasks cannot settle the eight-family comparison.

**Next.** Trace the three PopQA exclusions and rescore archived outputs at zero GPU-hours. Independently time a paired calibration pilot on exposed items. We do not yet know its GPU cost.
~~~

~~~research-md
# Equal-memory allocation for long-context language models — research overview

## Problem

The project seeks a benchmark-free way to allocate weight precision, key and value cache precision, and pruning under a hard memory limit. A locked choice must beat both grid and knapsack at 5.155 and 5.762 GiB on Qwen3-8B, with no significant loss at eight other budgets. The primary score averages eight task families. Each comparison also retains task scores, generated answers and token-level evidence.

## What is established

No project mechanism has passed an audited experiment. Verified HELMET and LongBench studies establish that long-context benchmarks cover different behaviors. Verified calibration studies report both substantial data sensitivity and robustness in newer models. A verified long-context quantization study finds task-dependent losses. None establishes why these two allocations differ.

The historical starting point is C-0001 (the archived baseline contrast). In one evaluation per configuration, knapsack beat the prose-fidelity search pick by 0.87 and 1.06 macro-score points at the two respective targets. C-0003 (the fixed-choice archive ceiling) records that even the best fixed choice among five independent configurations lost at both targets. These are archive observations. E-0001 (the fresh-item and baseline-output audit) ended inconclusively because the required grid outputs were missing.

## Current hypotheses

C-0022 (fresh-item exhaustion) and C-0029 (false demonstration exclusions) are hypothesized and can coexist. Trace each excluded source item to the original prompt. PopQA has three disputed exclusions. C-0023 (insufficient joint power) remains hypothesized pending fresh coverage and paired baseline outputs. C-0031 (overconfident archived intervals) can be tested now by resampling shared queries at fixed task weights.

C-0030 (shared errors among the five configurations) is hypothesized. An item-wise hindsight score can measure how much loss survives even perfect switching among those configurations. C-0032 (calibration-draw sensitivity) is hypothesized. Compare both intact allocations using the same calibration sample within each of three independent replicates.

C-0033 (unstable search choices) is hypothesized. Reseed the same search and compare allocation distance, repeatability of the objective and diagnostic score spread. C-0034 (attention-key precision and retrieval) is hypothesized. Check whether independent allocations vary enough in key precision at equal memory before interpreting their retrieval slopes.

C-0024 (constant class preference), C-0025 (improved question ordering) and C-0026 (question-dependent shifts preserving ordering) remain competing hypotheses for the coarse question-classification gain. Fixed-map label log odds distinguish them. C-0012 (preference for a label string) remains hypothesized in the ledger, although label-renaming observations favor class-dependent errors. C-0027 (a genuine retrieval-augmented answer advantage) and C-0028 (alias-scoring artifacts) remain hypothesized pending blinded entity adjudication, including answers tied by the automated scorer.

## Tried and dropped

Reweighting prose fidelity and numerous alternative readings failed to produce a reliable selector. Previously closed copy, retrieval-flip and margin probes have no new distinguishing prediction. Uniform sampling as a search-space kill test remains shelved. The old panel can reject a metric, but favorable rankings on it cannot validate adoption. The length-transfer and late-incumbent movement questions remain parked.

## Open questions and next step

We do not know the joint detectable margin, whether independent search reaches a winning allocation, or whether calibration changes the paired gap. Start with the zero-GPU-hour provenance trace, clustered rescore and item-wise ceiling. Independently time the calibration replay and fixed-map label replay on exposed prompts. A six-task study can provide diagnostic evidence. Replacing the primary endpoint requires a PI decision.
~~~

```threads
threads:
  - problem: C-0011
    key_hypothesis: C-0030
    key_solution: null
    why: "The item-wise historical ceiling can establish whether the five available configurations share losses before additional search compute is committed."
  - problem: C-0014
    key_hypothesis: C-0022
    key_solution: null
    why: "An auditable exposure record for every cluster in one required task would establish a direct obstruction to the fresh eight-family verdict."
  - problem: C-0015
    key_hypothesis: C-0032
    key_solution: null
    why: "Shared calibration draws directly measure whether the paired advantage survives recalibration at fixed allocations."
  - problem: C-0016
    key_hypothesis: C-0025
    key_solution: null
    why: "Within-pair question ordering can distinguish a discrimination gain from a preference shift on the task where compression exceeds full precision."
  - problem: C-0019
    key_hypothesis: C-0030
    key_solution: null
    why: "Comparing item-wise successes and output types can reveal which failure modes persist across all five archived configurations."
  - problem: C-0020
    key_hypothesis: C-0024
    key_solution: null
    why: "The fixed-map offset test has explicit tolerances that distinguish constant preference from question-dependent changes."
  - problem: C-0021
    key_hypothesis: C-0028
    key_solution: null
    why: "Blinded entity adjudication including scorer ties can determine whether alias scoring explains the archived retrieval advantage."
```