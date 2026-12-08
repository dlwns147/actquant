Merged synthesis follows. It fixes all 13 issues the faithfulness checker raised.

# Phase C synthesis: iteration 14, Stage S3 (competing hypotheses), main thread

**Summary.** The two candidates offer largely separate sets of hypotheses for C-0011, the open question of whether a candidate pool built without the knapsack contains a configuration that fits the memory budget and beats both the knapsack and grid at 5.155 and 5.762 GiB.

- **Candidate A** has two "boring" explanations: memory miscounting, and a small pool combined with evaluation noise. It also has four mechanisms:
  - error lying in answer-discriminating directions;
  - module precision thresholds;
  - compression correcting errors made by the 16-bit reference model;
  - stability under shuffling.
- **Candidate B** has three generation-error mechanisms (address collision, obsolete value, early stopping) and a task-panel effect.

The two reviews disagree on which candidate is better. The most important disagreement is factual and cheap to settle. Archived per-task tables put the knapsack's surviving target-budget gains on TREC classification, not json_kv retrieval, which weighs against B's retrieval hypotheses at the target budgets. The ranking below is therefore conditional. Zero-GPU checks of the archive come first. Then come short timing and event-count smoke tests of both proposed GPU probes, and only after that a choice between them. Confidence in any single hypothesis is low. Confidence in the ordering of the checks is moderate.

**Terms used throughout.**
- **Knapsack:** the sensitivity-based allocator that serves only as a baseline.
- **Grid:** a preset baseline configuration.
- **FP16:** the uncompressed 16-bit floating-point reference model.
- **s0le:** the configuration picked by the original search.
- **J:** the project's prose-fidelity search score, measured as distance from FP16 outputs on prose.
- **W/K/V bits:** weight, key-cache and value-cache precision.
- **ICL:** in-context learning.
- **TREC:** a question-classification benchmark with coarse and fine label sets.
- **Fresh six-task verdict:** the prospective evaluation on json_kv, kilt_nq, kilt_triviaqa, kilt_hotpotqa, banking77 and clinic150.

---

## 1. Convergent

- **The target is C-0011.** C-0014 (which effect sizes the prospective verdict can resolve) and C-0029 (inferred demonstration exposure wrongly excluding fresh clusters) get no new hypotheses. Both candidates treat them only as constraints. [OBS:candidates/A.md] [OBS:candidates/B.md]
  - **Permission to proceed is not the same as resolving either question.** The PI's 2026-12-03 decision allows evaluation on cleared items in the fresh six-task verdict. [OBS:process/directives.md]
  - **C-0014 is still open.** The minimum detectable advantage is unknown. C-0023 (paired variance limits the joint verdict) is unresolved. The only figure is an exploratory simulation on HELMET-50 residuals that gives delta80, the margin needed for 80% joint power, of about 1.7 macro points. It is not an audited measurement. [OBS:process/directives.md]
  - **C-0029 is still open.** The E-0007 exposure audit is locked and deferred. [OBS:prev/decision.yaml]
- **The knapsack is a baseline only.** Nothing is read off its allocation. [OBS:process/directives.md]
- **What counts as success.** PoC scoring uses only benchmark-free synthetic prompts or the fresh six-task verdict. Success means positive lower bounds against both baselines at both target budgets, plus no significant loss on the historical panel. [OBS:process/directives.md]
- **Neither candidate searched the literature this session.** Every proposed research gap is therefore unverified (see §5). [OBS:candidates/A.md] [OBS:reviews/R2.md]
- **Independent mechanisms should become separate threads,** each with a minimal GPU PoC. [OBS:candidates/A.md] [OBS:candidates/B.md]

## 2. Divergent (single-source points that survived review)

### From A

- **H1. Memory accounting artifact (boring; C-0037).**
  - *Mechanism:* the arms may count group-size scales and zero points, pruning masks or KV-group rounding differently.
  - *Corrected test:* within each configuration, compare the bytes the configuration reports with bytes recomputed independently under one formula. Record whether any discrepancy changes eligibility (memory ≤ b) or changes the baseline comparison. Two configurations that are both counted correctly may legitimately differ in total size under the same cap. [OBS:reviews/R1.md]
  - *Prior:* low. G-0143 (a json_kv part-swap check) shows overspend checks have been done before: an attention hybrid overspent by 0.020 GiB. [OBS:knowledge/graveyard.jsonl]
  - *Cost:* 0 GPU-hours.
- **H2. Small pool plus evaluation noise (boring; C-0038).**
  - *Mechanism:* the five independent arms are too few, and they were all picked by J-family scores.
  - *Corrected as a bounded claim:* "at least 10% of uniformly sampled feasible configurations at each target score at or above the knapsack on fresh items."
    - With n = 30 per target, a pool at that prevalence contains at least one such configuration with probability 1 − 0.9³⁰ ≈ 0.96. [INFER]
    - A null bounds prevalence below about 10%. It is inconclusive about whether a winner exists at all. [OBS:reviews/R1.md]
    - G-0091 (the R15 archive witness test) forecast about 1% prevalence and about 300 A100-hours. At 1% prevalence, n = 30 detects a winner with probability of only about 0.26. [OBS:knowledge/graveyard.jsonl] [INFER]
  - *Two kinds of spread:* score variation across configurations is not the same as uncertainty in one paired difference. Neither has been measured on fresh items. C-0023 is not a measured noise floor. A's thresholds of 0.7 and 0.3 points for the standard deviation are dropped as unjustified. [OBS:reviews/R2.md]
  - *Item use:* exploration has to run on items disjoint from the final verdict items, or on regenerated items. [OBS:reviews/R2.md]
  - *Revival:* revival of G-0091 has not been demonstrated (see §3).
- **H3. Error inside answer-discriminating directions (C-0039).** Benchmark decisions depend on logit differences between the answer and its competitors. These change only through the part of the final-state error that lies in the span of competitor unembedding differences. The knapsack may have more total error but less error in that subspace.
  - *Correction:* use matched prefixes and a common competitor set. Measure free-running outcomes separately. [OBS:reviews/R1.md]
  - *Nearest prior attempts:* G-entries for margin crossing / Bayes risk and R10 spectral S. Their failure is evidence against H3. [OBS:knowledge/graveyard.jsonl]
  - *Prior:* medium-low.
- **H4. Module precision thresholds (C-0040).** Damage is a hinge function of precision in a few modules.
  - *Correction:* fit the thresholds only on independently generated, benchmark-free calibration data, and lock the selector's choice before the fresh verdict. Fits to benchmark scores are restricted to retrospective diagnosis. Training a selector on benchmark outcomes violates benchmark-free selection even when the verdict items are held out. [OBS:CHARTER.md]
  - *Nearest prior attempt:* the 21-cell axis-alone benchmark damage map.
  - *Prior:* low-medium.
- **H5. Compression corrects errors made by FP16 (C-0041).** On items where the knapsack and s0le disagree, take each arm's exclusive wins. Report three things per arm:
  - the count of those wins on which FP16 was wrong;
  - the fraction of those wins on which FP16 was wrong;
  - their contribution to the task score.

  Report all three because a larger set of wins can give a larger count with a smaller fraction. [OBS:reviews/R1.md]
  - *Support:* TREC coarse accuracy, the knapsack's 0.789 against FP16's 0.680. [OBS:C-0008]
  - *Note:* calibration work shows prompt-induced label bias can be corrected [FACT:arXiv:2102.09690]. That is not evidence that quantization did so here.
  - *Overlap:* T01 and T02 own the TREC-coarse mechanism.
  - *Cost:* 0 GPU-hours if stored FP16 outputs exist beyond TREC, Banking77 and Clinic150. Whether they do is unknown; listing `save/awq_table/*fp16*` settles it.
- **H6. Stability under shuffling (C-0042).** The arm's self-consistency under transformations that should leave the answer unchanged, measured with no FP16 reference.
  - *Correction:* the prediction and the falsifier now use the same statistic, the agreement rate across shuffles. Correctness is reported separately, because a model that always gives the same wrong answer scores perfectly on agreement. [OBS:reviews/R1.md]
  - *Nearest prior attempts:* R6 crossed-context M and CRF (counterfactual-response fidelity). Both were scored relative to FP16 and failed.
  - *Prior:* medium-low.
- **Byte audit and the FP16-overlap read** are zero-GPU gates (see H1 and H5).

### From B

- **Address collision (C-0043).** Compression makes two keys indistinguishable, so both queries retrieve one record.
  - *Signature:* after the payloads are exchanged, the error follows the physical record, meaning a key occurrence at a specific context position.
  - *Required controls:* a condition in which payloads share a prefix and diverge later, so the observed suffix-copy failures are covered. Counterbalanced positions, so a "last record" bias is ruled out. [OBS:reviews/R1.md]
  - *Nearest prior attempts:* G-0065 (KVR synthetic key/value retrieval, closed) and G-0083 (R10 expected retrieval flips, withdrawn). C-0043 differs because it predicts *which wrong payload appears*, not a scalar retrieval score. [OBS:knowledge/graveyard.jsonl]
  - *Prior:* medium for retrieval, low for the target gap.
- **Obsolete value (C-0044).** After an update, the model emits the superseded payload for the correct key, and the error follows the reversed update order.
  - *Nearest prior attempt:* G-0065.
  - *Prior:* low.
- **Panel composition (existing C-0036).** Re-score the same archived outputs under the six-task and eight-family weights, at 0 GPU-hours. B notes that TREC contributed to the historical gap and is missing from the fresh panel. [OBS:candidates/B.md]
- **Selection protocol, preserved in full.** [OBS:candidates/B.md]
  - One common, predeclared pool of feasible configurations generated independently of the knapsack, with s0le as an anchor.
  - A separate locked pick per thread.
  - If candidates tie or the event never occurs, record "no selection evidence".
  - Paired fresh comparisons of each pick against both baselines on the same items, accounting for the multiple picks.
  - A shared pick cannot distinguish the metrics that chose it.
  - A synthetic error signature alone does not show that its selector wins.
  - A retrospective upper bound for the permitted pool is still needed. The known bound covers only five configurations. [OBS:reviews/R1.md]

## 3. Conflicts

| Conflict | Resolving action | Cost |
|---|---|---|
| **Relevance of the retrieval hypotheses.** One review: B's retrieval mechanisms are the best discriminators. Other review: G-0141 (full task table) puts the surviving target gains on trec_fine (+7.9 at 5.155 GiB) and trec_coarse (+9.7 at 5.762 GiB), and the json_kv gain (+19.0) appears only at 4.548 GiB. | Read the archived per-task tables and generated tokens at 5.155 and 5.762 GiB. Record json_kv's paired contribution to the macro gap and the count of suffix-copy failures. | 0 GPU-h |
| **Which GPU probe is best per GPU-hour.** A: a combined logit probe on an L40S GPU that measures subspace error energy and shuffle agreement, estimated at 4–8 GPU-h from reasoning only. B: the crossed retrieval probe, with throughput unknown. The archive read above shows whether retrieval matters at the targets. It does not measure probe throughput or how often informative events occur. | Smoke-test each probe on one item, then time about 20 prompts and count informative events: answer flips, disagreements across shuffles, competing-payload or obsolete-payload errors. | ≈1–2 GPU-h each (unmeasured) |
| **Uniform sample.** A says it answers C-0011 directly. One review calls that fatal, because a finite null cannot rule out a winner. The other review says the plan spends fresh items. | Treat it as the bounded prevalence claim in C-0038. Time one verdict run from the stored `m_helmet200_a100` jobs. State whether the prediction of at least 10% prevalence meets the revival condition of G-0091 (the archive witness test). | 0 GPU-h to cost |
| **Early stopping (B's termination hypothesis, now C-0045).** B argues that it revives G-0137 (format-failure explanation, closed because ordinary wrong answers dominated). One review says B offers no new observation. | Count actual greedy stop decisions after a correct proper prefix of the gold answer in the stored generations at the targets, and compare that count with the archived exact-match losses. | 0 GPU-h |

## 4. Dropped

- **A's claim that the uniform sample "answers C-0011 directly"** (fatal per one review). A finite null cannot establish that no winner exists. The claim is replaced by the bounded claim in C-0038.
- **A's SD thresholds of 0.7 and 0.3 points.** They were not derived from any measurement.
- **A's plan to fit thresholds on fresh verdict scores** and then select with them. This violates the charter's benchmark-free selection rule.
- **A's "every FP16-fidelity reading" wording.** Signed-drift H3, a fidelity reading, favoured the knapsack at both targets, though it also did so wrongly at 5.357 GiB. [OBS:knowledge/claims.jsonl]
- **B's probability formula for termination.** It describes sampling, but the verdict uses greedy decoding. Actual stop decisions are counted instead.
- **Termination as a live hypothesis** is not dropped but parked as C-0045, pending the stop-decision count in §3.

## 5. Ranked shortlist

1. **Byte audit for C-0037** (0 GPU-h). If it fails, every comparison is invalid.
2. **Zero-GPU archive reads** (0 GPU-h):
   - the FP16 overlap for C-0041, if FP16 outputs exist;
   - the target-budget json_kv contribution and stop-decision counts, which settle conflict 1 and C-0045;
   - the panel re-score for C-0036.
3. **Smoke tests with timing and event counts** for both GPU probes (about 2–4 GPU-h in total, unmeasured). Choose between the A probe and the B probe only after these, because the ranking depends on event frequency.
4. **Literature and prior-attempt checks** before any C-0039, C-0040, C-0042, C-0043 or C-0044 thread can advance to preregistration. Suggested queries:
   - logit-difference subspace error under quantization;
   - permutation consistency of in-context learning under compression;
   - module-wise precision thresholds;
   - key/value-retrieval collision and stale-value errors in compressed long-context models.

   Until those checks are done, these gaps are unverified. The calibration reference does not verify any of them.
5. **Uniform-sample prevalence test for C-0038,** only after the cost is known and G-0091 is addressed.

## 6. Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0037","kind":"hypothesis","title":"Memory miscounting inflates knapsack advantage","statement":"The knapsack's archived advantage at 5.155 and 5.762 GiB partly reflects memory miscounting, where a configuration's reported bytes differ from bytes recomputed with one formula covering weights, scales, zero points, KV codes and pruning masks.","status":"hypothesized","evidence":[],"parents":["C-0011"],"predictions":["For at least one compared configuration at 5.155 or 5.762 GiB, the absolute difference between reported and independently recomputed bytes exceeds 0.5% of the budget and either makes the configuration infeasible (memory > b) or reverses which arm uses more memory in the knapsack-versus-s0le comparison."],"falsified_by":"For every archived configuration at both target budgets, reported and independently recomputed bytes agree within 0.5% of the budget and no eligibility status or baseline memory ordering changes.","source":"A"}
{"op":"add","id":"C-0038","kind":"hypothesis","title":"Small pool plus noise hides winners","statement":"At least 10% of uniformly sampled memory-feasible Qwen3-8B 16K configurations at each of 5.155 and 5.762 GiB score at or above the knapsack on fresh six-task items, so the five archived J-selected arms were too few to contain one.","status":"hypothesized","evidence":[],"parents":["C-0011"],"predictions":["In a metric-free uniform sample of 30 feasible configurations per target, scored on fresh items disjoint from the final verdict items, at least one configuration per target matches or exceeds the knapsack point estimate (probability about 0.96 if prevalence is 10%)."],"falsified_by":"No sampled configuration reaches the knapsack point estimate at either target, which bounds prevalence below about 10% but is inconclusive about whether any winner exists; score spread across configurations and uncertainty of one paired difference are reported separately.","source":"A"}
{"op":"add","id":"C-0039","kind":"hypothesis","title":"Error projected onto answer-discriminating directions","statement":"At 5.155 and 5.762 GiB the knapsack has larger total final-hidden-state error than s0le but smaller error energy in the subspace spanned by unembedding differences between the answer and its top competitors, which FP16-fidelity scores do not separate.","status":"hypothesized","evidence":[],"parents":["C-0011"],"predictions":["On matched prefixes with a common top-5 competitor set, the knapsack has lower in-subspace error energy and higher orthogonal error energy than s0le at both target budgets."],"falsified_by":"In-subspace error energy ranks the knapsack worse than s0le at either target budget, or ranks the arms the same way as total error.","source":"A"}
{"op":"add","id":"C-0040","kind":"hypothesis","title":"Module precision thresholds cause benchmark damage","statement":"Benchmark damage from compression is a hinge function of precision in a few specific modules, and J-selected configurations violate thresholds that the knapsack respects.","status":"hypothesized","evidence":[],"parents":["C-0011"],"predictions":["Thresholds fitted only on independently generated benchmark-free calibration data explain held-out calibration damage better than a linear model in mean W, K and V bits, and the selector's choice is locked before any fresh verdict."],"falsified_by":"A piecewise model with at most three module thresholds does not beat the linear model on held-out calibration configurations, or J-selected arms satisfy every fitted threshold.","source":"A"}
{"op":"add","id":"C-0041","kind":"hypothesis","title":"Compression corrects FP16 reference errors","statement":"Part of the knapsack's target-budget advantage over s0le comes from items where the 16-bit reference model is wrong and the knapsack is right, so FP16-referenced metrics score that gain as damage.","status":"hypothesized","evidence":[{"type":"log","ref":"C-0008"}],"parents":["C-0011"],"predictions":["Among items correct only for the knapsack versus only for s0le at 5.155 and 5.762 GiB, the knapsack's exclusive wins have a higher FP16-wrong fraction, a higher FP16-wrong count and a larger FP16-wrong score contribution than s0le's, in at least one task family besides TREC coarse."],"falsified_by":"In every task family other than TREC coarse, the FP16-wrong fraction among the knapsack's exclusive wins is not above s0le's within the paired interval.","source":"A"}
{"op":"add","id":"C-0042","kind":"hypothesis","title":"Answer stability under shuffling explains wins","statement":"Benchmark ranking of compressed configurations follows the agreement rate of each configuration's own answers across shuffles of demonstrations or documents that leave the correct answer unchanged, without any FP16 reference.","status":"hypothesized","evidence":[],"parents":["C-0011"],"predictions":["On synthetic benchmark-free prompts, the shuffle agreement rate is higher for the knapsack than for s0le at 5.155 and 5.762 GiB and lower at 4.548 and 5.357 GiB; correctness is reported separately."],"falsified_by":"The shuffle agreement rate orders the knapsack and s0le opposite to the archived verdict sign at two or more of the four budgets, or every arm's shuffle agreement rate exceeds 0.98.","source":"A"}
{"op":"add","id":"C-0043","kind":"hypothesis","title":"Compressed keys collide in retrieval","statement":"Weight, cache or pruning error makes two distinct keys indistinguishable, so queries for either key retrieve the same physical record (a key occurrence at a fixed context position).","status":"hypothesized","evidence":[],"parents":["C-0011"],"predictions":["In synthetic two-key records with exchanged payloads, shared-prefix payloads and counterbalanced positions, excess errors of the worse arm return the other record's payload and follow the physical record after payload exchange."],"falsified_by":"After payload exchange with counterbalanced positions, wrong answers follow the payload or position rather than the record, or the paired collision excess has an upper bound near zero.","source":"B"}
{"op":"add","id":"C-0044","kind":"hypothesis","title":"Compressed model returns obsolete value","statement":"Compression preserves correct key addressing but causes the model to emit the superseded value of a key that was updated later in the context.","status":"hypothesized","evidence":[],"parents":["C-0011"],"predictions":["On synthetic records with a latest-entry-wins rule, the error follows whichever payload is obsolete when update order is reversed, while queries to an unchanged key stay correct."],"falsified_by":"Errors show a fixed preference for one payload across both update orders, or the unchanged key fails equally often.","source":"B"}
{"op":"add","id":"C-0045","kind":"hypothesis","title":"Early stopping after a correct prefix","statement":"Compression raises the end-of-sequence logit above the required next token after a correct proper prefix of the gold answer, causing exact-match losses under greedy decoding.","status":"parked","evidence":[],"parents":["C-0011"],"predictions":["In stored target-budget generations, greedy stop decisions after a correct proper gold prefix account for a material share of the paired exact-match deficit."],"falsified_by":"Counted stop-after-correct-prefix events in stored generations at 5.155 and 5.762 GiB have an upper bound below the observed exact-match deficit.","source":"B","notes":"Parked: revival of G-0137 (format-failure explanation) is not demonstrated until the zero-GPU stop-decision count shows such events explain archived losses."}
{"op":"update","id":"C-0011","status":"open","notes":"Iteration 14 S3: competing explanations are C-0037 to C-0045 plus C-0036. A finite uniform sample can only bound winner prevalence; it cannot settle existence."}
{"op":"update","id":"C-0036","status":"open","notes":"Retained as the panel-composition hypothesis for the target gap; 0 GPU-h re-score of identical archived outputs under six-task and eight-family weights."}
```

```refs-jsonl
{"id":"arXiv:2102.09690","title":"Calibrate Before Use: Improving Few-Shot Performance of Language Models"}
```

```threads
threads:
  - problem: C-0011
    key_hypothesis: C-0039
    key_solution: null
    why: "Error in answer-discriminating directions is the leading proposed explanation for why FP16-fidelity scores misrank the knapsack, but the competing explanations (compression correcting FP16 reference errors and stability under shuffling) stay live until zero-GPU archive reads and probe timing decide between them."
  - problem: C-0014
    key_hypothesis: C-0023
    key_solution: null
    why: "The fresh six-task decision lets evaluation proceed, but the smallest detectable advantage is still unknown, so any null from a new search metric may be uninterpretable."
```

~~~brief
**What changed.** The knapsack's lead over our search pick now has nine competing explanations with distinct predictions, instead of one open question.
**Question.** Does a configuration pool built without the knapsack allocator (a sensitivity-based baseline) contain one that beats both the knapsack and a preset grid at 5.155 and 5.762 GiB? If not, why does the knapsack win?
**Result.** Two explanations are mundane: memory is miscounted, or the five configurations judged so far are too few. Four concern how compression error reaches decisions: error along answer-separating directions, a few modules with hard precision thresholds, compression fixing mistakes of the uncompressed 16-bit (FP16) model, and answer stability under shuffled inputs. Three concern retrieval generations: colliding keys, outdated values, and early stopping. Early stopping is parked.
**Why we think so.** All of this is reasoning only. One archived comparison supports the fourth. On TREC, a question-classification task, the knapsack scores 0.789 accuracy against 0.680 for FP16.
**What would prove it wrong.** Each idea has its own test. Recomputed memory matching reported memory kills miscounting.
**Disagreements.** The models disagree on whether the retrieval ideas matter at the target budgets, because archived gains there are in TREC. They also disagree on which GPU probe to run first.
**Next.** First, free checks of the archive: memory, FP16 overlap, and the target-budget retrieval share. Then timing tests of both probes, about 2–4 GPU-hours. Literature checks must come before any preregistration.
~~~

~~~research-md
# Mixed-precision search for long-context models — research overview
## Problem
We want one benchmark-free procedure that allocates weight precision, key/value cache precision and pruning under a hard memory limit. Its locked choices must beat both a sensitivity-based knapsack and a preset grid on fresh items. On Qwen3-8B at 16K context, the archived knapsack beat the original search pick (s0le) by 0.87 macro points at 5.155 GiB and 1.06 at 5.762 GiB. C-0003 records that even the best of five archived independent configurations fell short by 1.01 and 0.92 points. Whether a different independent pool contains a winner (C-0011) is open.

The verdict now uses a "fresh six-task" panel: json_kv, three KILT question-answering tasks, banking77 and clinic150. Success requires positive lower bounds at both targets, plus no significant loss on the historical panel.

## What is established
Verified papers establish that HELMET categories correlate weakly and that LongBench covers distinct capabilities (arXiv:2410.02694, arXiv:2308.14508). No audited experiment has established a project mechanism.

E-0001 (the fresh-item and baseline-output audit) ended inconclusive, because no 200-item HELMET grid verdict exists at any budget. Its fresh-cluster counts are preliminary and await formal audit:
- json_kv 373;
- kilt_nq 792, kilt_triviaqa 756, kilt_hotpotqa 753;
- banking77 2375, clinic150 2392;
- zero for LongBench-16K, msmarco and TREC.

## Current hypotheses
All of the following are reasoning only.
- **C-0037 (memory miscounting).** Compare reported with recomputed bytes for each configuration; no GPU needed.
- **C-0038 (small pool plus noise).** A uniform sample of 30 configurations per target can only bound how common winners are (below about 10%). A null does not show that no winner exists.
- **C-0039 (error in answer-separating directions).** C-0042 (answer stability under shuffling) is a competitor. Both are tested by a short probe on an L40S GPU.
- **C-0040 (module precision thresholds).** Fitted only on benchmark-free calibration data.
- **C-0041 (compression correcting errors of the 16-bit model).** Tested from stored outputs.
- **C-0043 and C-0044 (key collision, obsolete value).** Tested by a crossed synthetic retrieval probe. They may not matter at the target budgets, where the archived gains are in TREC.
- **C-0045 (early stopping).** Parked until stored stop decisions are counted.
- **C-0036 (task-panel reweighting).** Does re-scoring the same archived outputs with six-task weights instead of eight-family weights change the sign of the knapsack contrast?
- **C-0031 (repeated queries narrow archived intervals).** Tested by cluster resampling.
- **Other threads:** C-0032 (calibration draw), C-0033 (seed near-ties), C-0034 (key precision, which must be restated as a derived quantity), and C-0024 to C-0026 (the TREC coarse mechanism).
- **C-0023 (variance-limited power).** Unresolved. An exploratory estimate of the margin needed is about 1.7 macro points.

## Tried and dropped
These failed or were closed:
- reweightings of prose fidelity;
- margin and spectral readings;
- synthetic key/value retrieval scores and expected retrieval flips;
- FP16-referenced context-response scores;
- format-failure explanations.

The archive witness test was not run because of its cost: a forecast of about 1% winner prevalence and about 300 A100-hours.

## Open questions and next step
1. **Free archive checks:** a memory recount; FP16 overlap; json_kv's share of the target gap and stop-decision counts; the panel re-score.
2. **Timing and event-count smoke tests of both GPU probes,** about 2–4 GPU-hours.
3. **Literature and prior-attempt checks** before any preregistration.

The minimum detectable advantage and the deferred exposure audit both remain open.
~~~