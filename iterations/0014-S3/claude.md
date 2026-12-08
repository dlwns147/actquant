# Stage S3, iteration 14, main thread: competing hypotheses for C-0011, with notes on C-0014 and C-0029

**Summary.** The main target is C-0011, the open question of whether any configuration pool built without the knapsack contains a feasible configuration that beats both the knapsack and grid at 5.155 and 5.762 GiB. In other words: is the bottleneck in how candidates are generated, or in how they are selected? I propose six hypotheses with different mechanisms. Two are "boring" explanations: an error in how memory is counted, and verdict variance or a small pool. Four are mechanisms that would each lead to a different kind of search metric or search method, which is what the PI's 2026-12-03 directive asks for. The best ratio of information to GPU time comes from two steps:

1. A free check that recomputes memory for every stored configuration with one formula.
2. One cheap L40S logit probe on the knapsack, s0le, grid and FP16 at both targets. It reads two quantities from the same forward passes.

A metric-free uniform sample answers C-0011 directly but costs far more. My confidence in the ranking is moderate. My confidence in any one hypothesis is low.

**What I read:**
- `CHARTER.md`, `process/directives.md`, `STATE.yaml` and `prev/decision.yaml`.
- The claim ledger `knowledge/claims.jsonl`, C-0001 to C-0036.
- The summaries in `knowledge/graveyard.jsonl`.
- The reference list in `knowledge/literature/refs.jsonl`.

I did not run any literature search this session. Every novelty statement below is therefore **not yet checked against literature**. Per the 2026-12-02 directive, that check has to happen before any of these becomes a preregistration. The cheapest way to do it is named under each hypothesis that needs it.

**About the other focus claims:**
- **C-0014** (which effect size the prospective verdict can resolve) is a power question. C-0023 (paired variance limits the joint verdict) and the PI's 2026-12-03 "fresh six-task" decision already cover it.
- **C-0029** (inferred demonstration exposures wrongly exclude fresh clusters) is owned by the locked E-0007 archive audit.

I generate no new hypotheses for those two. Their only role here is as a constraint: every PoC below is scored only on the fresh six-task set (json_kv, kilt_nq, kilt_triviaqa, kilt_hotpotqa, banking77, clinic150) or on benchmark-free synthetic prompts. [OBS:process/directives.md]

---

## Background facts the hypotheses must explain

- **F1.** The knapsack beats s0le, our J-search pick, on the eight-family macro by +0.87 [+0.11, +1.60] at 5.155 GiB and +1.06 [+0.38, +1.75] at 5.762 GiB. It loses at 4.548 and 5.357 GiB. These are paired 95% intervals on the enlarged verdict. [OBS:C-0001]
- **F2.** Every FP16-fidelity reading tried so far ranks the knapsack *below* s0le at both targets. That includes J, TR, D, zero-drift H3 and retokenization. [OBS:C-0002]
- **F3.** On the five knapsack-independent arms that have verdicts, even a benchmark oracle trails the knapsack by 1.01 and 0.92 macro points at the two targets. [OBS:C-0003]
- **F4.** No metric-free uniform sample has ever been scored on the verdict. [OBS:C-0004]
- **F5.** The knapsack beats FP16 itself on TREC coarse: 0.789 vs 0.680 accuracy. It only matches FP16 on TREC fine and Banking77. [OBS:C-0008]
- **F6.** Errors that survive label renaming stay with the same class. s0le has more same-class persistence than the knapsack at 5.762 GiB: +0.021 [+0.005, +0.037]. [OBS:C-0013]
- **F7.** At 5.762 GiB both arms have first-token top-1 of 1.000 on ICL, yet 38 items are correct only for the knapsack and 5 only for s0le. [OBS:C-0005]
- **F8.** At 4.548 GiB, json_kv failures are suffix-copy errors. [OBS:C-0006]

---

## H1 (boring): memory accounting artifact

**Mechanism.** The knapsack and the search arms may count memory differently, for example in group-size scale/zero overhead, pruned-channel bookkeeping, or rounding of KV group sizes. If so, the knapsack really spends more bytes than s0le at the same nominal budget, and its win partly reflects extra memory.

**Unique prediction.** Recompute bytes for every `archs.csv` configuration with one formula that counts weights, scales, zero points, KV codes and the pruning mask. The knapsack then sits above s0le and above the five independent arms at 5.155 and 5.762 GiB, by an amount that matters for the verdict. If the gap reverses or shrinks at 4.548 and 5.357 GiB, that would also match F1's sign pattern. No other hypothesis predicts a byte difference.

**Falsified by.** Equal recomputed bytes, within about 0.5% of the budget, for all arms at both targets.

**Evidence.**
- For: the charter states memory ≤ b as a hard bound but does not say whether every arm uses the same formula. [INFER]
- Against: the knapsack has been audited as a comparator many times, and nothing in the ledger reports an accounting mismatch. [OBS:context/LEDGER.md (no such entry found in the graveyard summaries)]

**Prior plausibility.** Low. Still worth testing first, because it costs no GPU time and would invalidate every other comparison.

**If true.** The fix is a comparator correction. It would not need a new metric, and the charter's success test would have to be restated.

---

## H2 (boring): small pool plus verdict variance

**Mechanism.** The independent pool at each target has five arms, and each was picked by a J-family score. F3's oracle deficit of about 1 point may just be what you get when the best of five correlated draws is compared with one high draw (the knapsack), under item variance and AWQ calibration-draw variance. Any reasonably large knapsack-independent sample would contain configurations that tie or beat it.

**Unique prediction.**
- In a metric-free uniform sample of feasible configurations at each target, scored on the fresh six-task verdict, the verdict scores are spread widely: their standard deviation is at least 0.7 macro points.
- The knapsack falls inside that distribution rather than above its maximum.
- Verdict score does **not** depend on any allocation feature beyond what chance would produce. That is what separates H2 from H3 and H4.

**Falsified by.** Either of these:
- the knapsack exceeds the sample maximum with a positive paired lower bound at both targets;
- the score spread is narrow, with a standard deviation under 0.3 macro points.

**Evidence.**
- For: F4 says this has never been tested. [OBS:C-0004] T04 and T05 (calibration draws and search-seed near-ties) are testing related variance sources. [OBS:STATE.yaml]
- Against: the knapsack's lead holds at two separate budgets with positive lower bounds. [OBS:C-0001]

**Prior plausibility.** Medium.

**If true.** The problem becomes a selector or verdict-design problem in the uniform pool, not one that needs a new metric reading. It also supplies the "metric-free uniform sample" arm of the §8 kill test.

**Overlap.** T04 (calibration draw) and T05 (seed near-ties) cover parts of this. H2 owns only the uniform-sample question, which neither thread owns. [OBS:STATE.yaml]

---

## H3: error direction relative to the decision subspace

**Mechanism.**
- A benchmark decision depends on the logit *difference* between the answer the model produces and its closest competitors, for example the class label (F6) or the answer identity (F7).
- That difference only changes through the part of the final-state error that lies in the span of the competitors' unembedding differences.
- FP16-fidelity readings integrate error over the whole vocabulary simplex, so they mostly measure error outside the decision subspace.
- The hypothesis is that the knapsack has a larger *total* error (which explains F2) but a smaller error *inside the decision subspace*.

**Unique prediction.** Run a forward pass on fresh or synthetic prompts and take the model's own greedy answer positions. Split the final-hidden-state error of each arm into two parts: the projection onto the top-k competitor unembedding-difference subspace (k ≈ 5), and the orthogonal remainder. The knapsack then has lower in-subspace error energy than s0le at 5.155 and 5.762 GiB, and higher orthogonal energy. The ordering reverses at 4.548 and 5.357 GiB. Only H3 predicts a sign split between the two components.

**Falsified by.** Either of these:
- the in-subspace energy ranks the arms the same way as total error, with the knapsack worse at both targets;
- the in-subspace ranking does not match the sign of F1 at three or more of the four budgets.

**Evidence.**
- For: F2 combined with F1. Every reading that integrates over the full simplex gets the targets wrong. [OBS:C-0002] F6 and F7 locate the errors in class or identity decisions. [OBS:C-0013] [OBS:C-0005]
- Against: several graveyard entries come close — "Margin crossing C, Bayes risk", "Margin shift", "First-answer-token axis price and flip model", and "R10 spectral S, repeated centred-logit error direction". They all failed or were closed.
- What differs: those were scalar margin or flip readings on FP16 teacher tokens, or a single dominant error direction. H3 is a split of hidden-state error into a competitor subspace and its complement, measured on the arm's own decisions. Whether that difference matters, or is just another reweighting of the same signal, is unknown. [INFER] Spectral S matching the targets only at 5.155 GiB is weak indirect support. [OBS:C-0002]

**Nearest previous attempt.** G "Margin crossing C, Bayes risk, estimated noise" and G "R10 spectral S".

**Literature check still needed.** Search for "logit difference subspace quantization error decision boundary LLM".

**Prior plausibility.** Medium-low. The idea is close to failed margin readings, but the split is new.

**If true.** It opens search metrics that price error only inside self-defined decision subspaces, with no benchmark labels.

---

## H4: a few catastrophic modules, a threshold effect

**Mechanism.** Benchmark damage may be a hinge function of precision in a small set of modules, for example specific K-cache layers or projections with outlier channels. Damage is near zero above some bit threshold and large below it. The knapsack's per-layer, FP16-referenced sensitivities pick up these hinges. J averages over tokens and documents, which hides them, so J-search reallocates bits away from hinge modules for small average gains.

**Unique prediction.** In a uniform sample (the same sample as H2), regress verdict score on per-module bits. A piecewise model with at most three module-specific thresholds explains far more variance than a linear model in mean W, K and V bits. J-pool arms violate at least one of those thresholds at the targets, and the knapsack violates none. Hypotheses H2, H3 and H5 do not predict a threshold structure.

**Constraint.** The thresholds have to be found from the uniform sample. They must never be read off the knapsack's allocation, because the charter bans that.

**Falsified by.** Either of these:
- no piecewise model beats the linear model on held-out sample configurations;
- J-pool arms satisfy every fitted threshold.

**Evidence.**
- For: the json_kv suffix-copy failures at 4.548 GiB are a discrete failure type. [OBS:C-0006]
- Against: "Select with a 21-cell axis-alone benchmark damage map", "Head-granular K precision" and "H20 enforcing gate/up bit order" did not help. They were selection rules on existing pools, not hinge tests on a uniform sample. [OBS:knowledge/graveyard.jsonl]
- C-0034, "key precision predicts retrieval loss" (T06, paused), is the monotone version of this idea. The PI rejected it as a heuristic. H4 differs because it predicts a nonlinearity located in specific modules. [OBS:process/directives.md]

**Nearest previous attempt.** "Select with a 21-cell axis-alone benchmark damage map".

**Prior plausibility.** Low-medium.

**If true.** It opens search methods that use constraints (feasibility thresholds found from benchmark-free probes) instead of scalar fidelity objectives.

---

## H5: quantization regularizes decision bias (gains above FP16)

**Mechanism.** Some quantization noise moves the model *toward* better decisions than FP16. For example, it can weaken a class-prior or recency bias in ICL, which is the effect that output-calibration methods target. Any metric referenced to FP16 must then score that change as damage. The knapsack's win would partly consist of items where FP16 itself is wrong.

**Unique prediction.**
- Take the items where the knapsack and s0le disagree at 5.155 and 5.762 GiB.
- Among the items that only the knapsack gets right, the share that FP16 also gets wrong is well above that share among the items only s0le gets right.
- The excess has a positive paired lower bound and appears in more than TREC coarse. H5 is the only hypothesis that predicts systematic gains above FP16.

**Falsified by.** Knapsack-only-correct items are mostly FP16-correct as well (FP16-wrong share ≤ that for s0le-only items, within the interval) in every task family apart from TREC coarse.

**Evidence.**
- For: F5 shows the knapsack beats FP16 on TREC coarse. [OBS:C-0008] Output calibration fixes ICL label bias (Calibrate Before Use, arXiv:2102.09690, listed in the project's reference file and not re-fetched this session). [OBS:knowledge/literature/refs.jsonl]
- Against: the knapsack only *matches* FP16 on TREC fine and Banking77. [OBS:C-0008] T01 and T02 are probing the TREC-coarse mechanism. [OBS:STATE.yaml]
- What H5 adds: it asks whether gains above FP16 explain the *macro* win across tasks. It does not ask *how* TREC coarse works.

**Nearest previous attempt.** G "Prose label NLL to explain above-teacher gains", which tried to turn this into a metric and failed. H5 is the diagnostic version of the claim.

**Prior plausibility.** Medium-low.

**If true.** It shows that any FP16-referenced metric has a hard limit. That points toward metrics built on decision quality with no reference model, such as H6's.

---

## H6: robustness of the model's own decisions under perturbations that should not change them

**Mechanism.** Long-context benchmark decisions fail when the quantized model's answer depends on irrelevant features of the context: the order of documents or demonstrations, where the evidence sits, or the names of distractors. Quantization error that grows along the context amplifies that dependence. The relevant quantity is the arm's *self-consistency* under transformations that leave the answer unchanged. Distance to FP16 is not the relevant quantity, and this is not a J variant.

**Unique prediction.** Build synthetic, benchmark-free prompts in which shuffling demonstrations or documents leaves the correct answer unchanged. On these prompts, each arm's agreement rate across shuffles orders the arms the way F1 does at all four budgets: knapsack ahead at 5.155 and 5.762 GiB, behind at 4.548 and 5.357 GiB. The knapsack's rate is also at FP16's level or higher. No hypothesis that references FP16 can predict that an arm is *more* consistent than FP16.

**Falsified by.** The consistency ordering disagrees with F1's sign at two or more of the four budgets, or every arm is consistent above 0.98 (a ceiling, so the probe carries no information).

**Evidence.**
- For: F6 shows that s0le's errors are persistent class decisions. [OBS:C-0013]
- Against: "Counterfactual-response fidelity CRF", "R6 crossed-context assignment M" and "Context-response R from replacing the oldest half of the prompt" were all scored *relative to FP16* and failed. Whether an invariance score with no FP16 reference behaves differently is unknown. [INFER]

**Nearest previous attempt.** G "R6 crossed-context M" and G "CRF".

**Literature check still needed.** Search for "permutation consistency in-context learning quantization".

**Prior plausibility.** Medium-low.

**If true.** It opens a family of benchmark-free search metrics without an FP16 reference: invariance scores on synthetic prompts.

---

## Discrimination table

Candidate measurements:
- **M1.** Recompute bytes for every `archs.csv` with one formula. CPU only, 0 GPU-h.
- **M2.** Metric-free uniform sample: about 24 feasible configurations per target, scored on the fresh six-task verdict on A100. Cost: 48 times the cost of one verdict run, which is unknown. The cheapest way to find it is to read the wall time of the stored `m_helmet200_a100` jobs. It probably needs several experiments to stay under the 64 GPU-h limit.
- **M3.** Overlap of discordant items with FP16 correctness, computed from stored verdict outputs. 0 GPU-h if FP16 verdict outputs exist. Whether they exist outside TREC, Banking77 and Clinic150 is unknown; the cheapest way to find out is to list `save/awq_table/*fp16*`.
- **M4.** Logit probe on L40S. Knapsack, s0le, grid and FP16 at four budgets, on about 200 synthetic prompts. It reads both the H3 subspace energy and the H6 shuffle consistency. Estimate: about 4–8 GPU-h. This is reasoning only; it has not been measured.
- **M5.** Piecewise-versus-linear fit on per-module bits. Uses M2's data, so no extra GPU time.

| Hypothesis | M1 bytes | M2 uniform sample | M3 FP16 overlap | M4a subspace energy | M4b shuffle consistency | M5 threshold fit |
|---|---|---|---|---|---|---|
| H1 accounting | knapsack spends more | — | — | — | — | — |
| H2 variance or small pool | equal | knapsack inside the spread; wide spread | no excess | no consistent sign | no consistent sign | linear fit as good as piecewise |
| H3 decision subspace | equal | some configurations beat the knapsack | no excess | knapsack lower in-subspace, higher orthogonal | not specific | not specific |
| H4 threshold modules | equal | bimodal scores | no excess | not specific | not specific | piecewise wins; J arms break a threshold |
| H5 gains above FP16 | equal | not specific | FP16-wrong share higher among knapsack-only wins | not specific | not specific | — |
| H6 self-consistency | equal | not specific | small excess possible | not specific | knapsack ≥ FP16; order matches F1 | — |

**Best measurement per GPU-hour.**
- First comes M1, at zero GPU-h. It is a gate: if H1 is true, every other comparison is invalid. Then M3, if the FP16 outputs exist.
- The single GPU measurement with the most discriminative power per GPU-hour is **M4**. One L40S run of a few GPU-hours gives two independent readings that separate H3 and H6 from each other and from H2. Each reading has a four-budget sign pattern fixed in advance, which makes a falsifier sharp.
- M2 is the only measurement that answers C-0011 directly and the only test of H2 and H4. Its cost is unknown and probably tens of GPU-hours, so it should run as its own thread in parallel, not wait on M4.

**Suggested thread split** (for the decision phase; independent work, per the PI's 2026-12-03 directive):
1. M1 + M3 gate (CPU only).
2. M4 probe for H3 and H6, a metric-mechanism thread.
3. M2 uniform sample, a generator-or-selector thread that also gives H4 its M5 fit.

## Parking lot
- The thresholds in H4 may move with context length (C-0010: Llama's lead grows from 16K to 64K, and Qwen3 shows recall losses at 32K). That is out of this S3's scope.

```brief
Stage S3 (competing hypotheses) for the main thread. The target is C-0011: does any pool of configurations built without the knapsack contain one that beats both the knapsack and grid at 5.155 and 5.762 GiB? I propose six mechanistically different explanations for why the knapsack wins:
(1) Boring: the arms count memory differently, so the knapsack really uses more bytes. Reasoning only; no evidence either way.
(2) Boring: the five independent arms are too few, and verdict noise does the rest. A uniform sample would contain configurations that tie or win. This has never been tested.
(3) Quantization error matters only in the small direction that separates the model's answer from its nearest competing answers. The knapsack may have more total error but less in that direction, which would explain why every FP16-fidelity metric ranks it wrongly. Reasoning, consistent with archived observations; close to earlier margin metrics that failed.
(4) A few modules have hard precision thresholds, and J-searched configurations break them. Reasoning only.
(5) Some quantization noise improves on FP16 decisions; on TREC coarse the knapsack scores 0.789 vs 0.680 for FP16. Any FP16-referenced metric must count that as damage. Supported only on TREC coarse so far.
(6) The real quantity is how stable the model's own answers stay when demonstrations or documents are shuffled, not distance to FP16. Reasoning only.
Recommended order: first a free CPU recomputation of memory for every stored configuration (tests 1). Then, if the stored FP16 outputs exist, a free check of whether the knapsack's extra wins are items FP16 gets wrong (tests 5). Then one L40S logit probe of a few GPU-hours on knapsack, s0le, grid and FP16, which reads hypotheses 3 and 6 from the same passes. In parallel, a metric-free uniform sample scored on the fresh six-task verdict answers C-0011 directly and tests 2 and 4. Its cost is not known yet; the cheapest way to find out is to read the wall time of the stored A100 verdict jobs. No literature search was done this session, so the novelty of hypotheses 3 and 6 is not yet checked. That check has to come before any preregistration.
```