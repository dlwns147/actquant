Of 200 batches in one Qwen3-8B compression search, 162 improved no memory budget. That count alone cannot tell us whether the search evaluated redundant allocations or whether even a well-ordered batch would have encountered few new records. [OBS:CHARTER.md] I propose a zero-GPU replay that asks a narrower, decidable question: given the same 50 proposals and only 25 full evaluations, does covering distinct feasible allocations recover more of the available improvement than the archived order, random order, and memory coverage alone? [INFER]

## Analysis

**C-0114 (why multi-budget search uses so many evaluations)** concerns the search method. The historical score \(J\) is the mean Jensen–Shannon divergence from the full-precision reference on 16 calibration documents. The archived picker, `s0le`, already minimizes measured \(J\) under each hard memory cap over all 10,520 archived configurations. That is the retrospective upper bound for a selector using this archive. The opportunity here is to reach a good feasible score with fewer evaluations. The historical search gives us one trajectory on which to test that possibility. [OBS:context/INDEX.md] [OBS:CHARTER.md]

**C-0118 (feasible allocation coverage predicts batch yield)** is the leading hypothesis. Two configurations can have similar memory footprints while changing different weight precisions, key/value cache groups, or pruned channels. If nearby *whole configurations* tend to produce similar calibration scores, evaluating several nearby configurations can leave a distinct, feasible configuration unrepresented. My prior is moderate to low: the archive contains the required configuration fields, but neither the record count nor the existence of those fields establishes that allocation distance predicts score. [OBS:/login2-data/leesangjun/SJ/actquant/search/save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats] [SPEC]

There is a conditional guarantee worth testing. Let \(S\) be the batch, \(Q\) the evaluated subset, \(m(x)\) memory, and \(d\) normalized Hamming distance between allocation decisions. At cap \(b\), let \(R_b\) be the greatest distance from any feasible proposal to its nearest **feasible** evaluated representative. If \(J\) is \(L\)-Lipschitz on that pool, the best evaluated feasible score exceeds the full-batch minimum by at most \(L R_b\): apply the inequality to the representative of the full-batch minimizer. A shared feasible incumbent can be included among the representatives. The bound can be vacuous if changing one layer sharply alters logits. Its empirical consequence is therefore essential: smaller feasible coverage radius must recover actual improvements at equal evaluation count. [INFER]

The nearest project precedents are **G-0093 (the existing four-axis surrogate-guided search)** and **G-0124 (prediction of missing combinations of weight and cache configurations)**. The proposed intervention changes the evaluation order within an already generated batch. It fits no component loss and constructs no crossed configurations. A prior published use of geometric batch selection is *Active Learning for Convolutional Neural Networks: A Core-Set Approach*. The specific delta is that a representative must satisfy the same memory cap as the proposal it represents, and success is measured by the best feasible whole-configuration score. *EvoPress: Accurate Dynamic Model Compression via Evolutionary Search* supplies a compression-search precedent and reports interactions among compression decisions. Neither paper establishes that Hamming coverage works in this archive. [OBS:knowledge/graveyard.jsonl] [FACT:arXiv:1708.00489] [FACT:arXiv:2410.14649] [Core-set paper](https://arxiv.org/abs/1708.00489) · [EvoPress](https://arxiv.org/abs/2410.14649)

### Ranked shortlist and discrimination table

Only the first explanation warrants a new research claim. The others are concrete rivals that can defeat it in the same replay. [INFER]

| Rank and explanation | Full batch versus entering incumbent | Allocation coverage versus memory-only coverage at 25 evaluations | Distinct prediction and falsifier |
|---|---|---|---|
| 1. Nearby allocation decisions produce redundant evaluations. Moderate-to-low prior because the geometry is unvalidated. [SPEC] | Some batches contain an accessible improvement. | Allocation coverage recovers materially more of the available gain. | A gain of at least 10 percentage points over the strongest rival warrants a live trial. Zero or negative advantage defeats the registered archive hypothesis. |
| 2. Feasibility accounts for the apparent geometric effect. Plausible because the budgets are nested. [INFER] | Useful proposals can serve different sets of caps. | Covering memory alone matches or exceeds allocation coverage. | An allocation advantage of at least 10 points over memory-only and the other rivals contradicts this explanation as a sufficient account. |
| 3. The proposal generator supplies few record breakers. High prior for at least part of the effect because 162 full batches missed every cap. [OBS:CHARTER.md] | Even an oracle ordering has zero gain on every no-record round. | Reordering can help only on rounds with an available gain. | A large recoverable gain that simple orders systematically miss would show that scarcity alone cannot explain evaluation efficiency on the productive rounds. |

The most informative measurement per GPU-hour is the **fraction of available feasible \(J\) improvement recovered at equal cost**, computed from complete stored scores. A replay can distinguish ordering quality conditional on the proposals. It cannot establish what a live generator would propose after receiving feedback from only half a batch. [INFER]

## Open questions

We do not know whether Hamming distance respects the few layer changes that matter most, or whether the archived order already prioritizes good candidates. Both questions affect the primary comparison. We also do not know whether a gain in \(J\) would improve benchmark decisions. A positive replay would justify a fresh online search comparison; only locked picks evaluated on fresh verdict items could establish downstream benefit. [INFER]

## Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0118","kind":"hypothesis","title":"Feasible allocation coverage predicts batch yield","statement":"Within logged Qwen3-8B joint weight, cache and pruning proposal batches, redundant allocation decisions make cap-aware geometric coverage recover more attainable calibration-score improvement at half-batch cost than archived ordering, uniform sampling or memory-only coverage.","status":"hypothesized","evidence":[],"parents":["C-0114"],"predictions":["At 25 complete evaluations out of 50 per logged round, feasible allocation coverage recovers at least 10 percentage points more available normalized J improvement across the ten caps than the strongest registered rival."],"falsified_by":"On the complete valid archive replay, feasible allocation coverage recovers no more available normalized J improvement than the strongest registered equal-cost rival.","if_true":"Teams running batched mixed-precision searches would prioritize proposals by coverage of distinct allocations under their deployment memory caps before paying for full calibration forwards.","source":"A"}
```

```refs-jsonl
{"id":"arXiv:1708.00489","title":"Active Learning for Convolutional Neural Networks: A Core-Set Approach"}
{"id":"arXiv:2410.14649","title":"EvoPress: Accurate Dynamic Model Compression via Evolutionary Search"}
```

```searches-jsonl
{"query":"https://arxiv.org/abs/1708.00489","where":"arXiv","purpose":"Verify the geometric batch-selection precedent for C-0118.","found":[{"id":"arXiv:1708.00489","title":"Active Learning for Convolutional Neural Networks: A Core-Set Approach","relevance":"high","note":"The paper selects batches through core-set geometry for active learning."}],"conclusion":"Geometric batch selection has prior art. The proposed test concerns cap-feasible representatives and feasible minimum score in compression search."}
{"query":"https://arxiv.org/abs/2410.14649","where":"arXiv","purpose":"Verify the whole-model evolutionary compression-search precedent.","found":[{"id":"arXiv:2410.14649","title":"EvoPress: Accurate Dynamic Model Compression via Evolutionary Search","relevance":"partial","note":"The study searches nonuniform compression profiles and reports interactions between compression decisions."}],"conclusion":"Whole-configuration search has a compression precedent. This source does not validate the proposed distance or the equal-evaluation replay prediction."}
```

~~~prereg
# Preregistration — Recovering feasible batch improvements at half cost

**In plain words.** For each historical round, give every policy the same entering incumbents, the same 50 proposed allocations and 25 complete score evaluations. Determine how much of the improvement available in the full batch each policy captures. Every round restarts from the actual historical state, so no policy claims credit for generating later batches.

- Type: discriminative
- Target claims: C-0118 (feasible allocation coverage predicts batch yield), under C-0114 (multi-budget search efficiency).
- Code change: small
- Depends on: none
- Size: Census of one Qwen3-8B search seed, 200 sequential batches, 50 proposals per batch and ten dependent caps. The historical account implies 38 productive rounds. There is zero sampling noise for the conditional finite-trace estimand with exact uniform-arm expectation. Across-search variance is unknown and cannot be estimated from this seed. Ten percentage points of recoverable gain is the minimum that warrants an online trial.
- Inputs: All project paths below are relative to the verified search root `/login2-data/leesangjun/SJ/actquant/search/`. Data files are `save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats`, `save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_history.json`, `save/awq_table/2611231600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_s0le/archs.csv` (exact budget values and final-minimum cross-check), and `config/qwen3.json`. Existing code is `tests/analysis/pick_convergence.py` and `utils/func.py`. The job wrapper is `/login2-data/leesangjun/sbatch/actquant/cpu_job.sh`. These paths were located during design.
- Start from: `tests/analysis/pick_convergence.py` reconstructs append-only round boundaries, exact cap values and 16,384-token memory. Copy that logic into a new CPU runner `tests/rloop/feasible_cover_replay.py`. Keep scores and row order private to the evaluator except for the archived-order rival.
- One-item command: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "python3 -u tests/rloop/feasible_cover_replay.py --round 1"`
- Expected fields: round, cap in GiB, entering J, full-batch best J, method, selected IDs, number of evaluations, feasible best J, normalized gain, coverage radius and sanity status. The exact uniform expectation has no selected-ID list.
- Question: Does allocation coverage recover appreciably more of the available feasible score improvement than the strongest equal-cost rival?

## Machine-readable predictions

```predictions
- claim: C-0118
  role: win
  metric: available_gain_recovered_pp
  group: allocation_cover
  vs: strongest_rival
  direction: above
  threshold: 10
  why: "Ten additional percentage points of attainable improvement at equal evaluation cost justify a fresh online search trial."
- claim: C-0118
  role: kill
  metric: available_gain_recovered_pp
  group: allocation_cover
  vs: strongest_rival
  direction: below
  threshold: 0
  why: "Failure to improve on the best simple rival removes the empirical reason to use allocation geometry on this archive."
```

## Design

Use one coordinate per linear-layer weight bit setting, one categorical `(bits, group size)` coordinate per layer for each key and value cache, and one pruning coordinate per layer for each key and value stream. Distance is the fraction of unequal coordinates. Memory-only coverage uses absolute difference in GiB. Both methods use the same deterministic rule and have no tuned parameters.

For each cap, seed the representatives with that cap's historical best feasible configuration. For every current proposal and every cap it satisfies, measure its distance to the nearest representative feasible at that cap. Choose the proposal in the pair with the largest distance, then add it as a representative at every cap it satisfies. Repeat without replacement. Break ties by ascending SHA-256 of canonical sorted-key allocation JSON, then by cap. If all remaining proposals exceed every cap, fill the unused slots in hash order. Selecting one proposal costs one complete evaluation regardless of how many caps it serves.

Compare against the first 25 rows in archived batch order, memory-only coverage, and exact expected performance of a uniform 25-of-50 subset. For uniform sampling, sort all 50 scores at each cap after replacing infeasible or worse-than-incumbent scores by the incumbent. The probability that rank \(k\), indexed from one, is the first sampled rank is \(\binom{50-k}{24}/\binom{50}{25}\). Use the strongest **aggregate** rival across the trace. Hold proposals, entering incumbents, full calibration scores, memory calculation and evaluation cost fixed. The full-batch oracle supplies the retrospective ceiling.

## Metrics and sanity

For round \(r\) and cap \(b\), with positive entering score \(I\), gain is \((I-\min(I,J_{\rm selected,feasible}))/I\). An empty feasible selection gives zero. The primary metric is 100 times summed selected gain divided by summed full-batch gain across all round-cap cells. Report each cap separately, including 5.155 and 5.762 GiB, the raw J differences, productive-round counts, coverage radii and the share of the aggregate advantage coming from its largest round. A cap with zero denominator is individually uninformative.

Before unmasking comparisons, reproduce historical final minima at every exact cap and verify round sizes and append boundaries. On a toy pool with one feasible improving proposal among 50, exact uniform selection must recover 50% of available gain. Plant a closer over-cap representative and verify it cannot cover the feasible winner at the tighter cap. Permuting rows and hidden scores must preserve geometric selections when incumbents are fixed. Invalid inputs, undefined aggregate denominator or failed sanity checks yield HOLD and suppress machine scoring.

## Decision rule

| Outcome on the complete trace | Interpretation | Claim status and next stage |
|---|---|---|
| Advantage ≥10 percentage points | Allocation geometry earns a prospective test. | At A, seek support limited to the logged-batch claim. At P, design the live comparison. |
| Advantage ≤0 points, including exact tie | At least one simple rival captures as much improvement. | At A, recommend refuting the registered claim and close this method. |
| Advantage between 0 and 10 points | The advantage is too small to warrant a live search. | At A, retain uncertainty and park the method. |
| Integrity failure | The comparison cannot answer the question. | Leave the claim hypothesized and return to D for repair. |

Apply the stated inclusive boundaries explicitly at exact ties. Report every rival even if one dominates. Benchmark task scores, generated tokens and logits are unavailable for these counterfactual subsets. A replay win authorizes no benchmark claim. A subsequent adoption test requires locked picks versus unchanged knapsack and hard-cap grid, fresh six-task results at both target caps, historical per-task checks at every cap, generated output types and gold-versus-emitted-token logit margins to locate any decision reversals.

## Budget and pseudocode

Maximum 0 GPU-hours and 2 CPU-job wall-clock hours. Use one CPU job. The smoke test reads one real round with its entering seed state.

```text
validate trace and memory accounting; run planted checks
for each round in original order:
    reconstruct entering incumbents using only earlier rows
    expose current allocation fields and memory to coverage policies
    lock the two geometric selections and archived prefix
    reveal complete scores; compute paired gains and exact uniform expectation
    advance common historical state using all 50 logged scores
aggregate gains; compare against maximum aggregate rival; export per-cap rows
```
~~~

```threads
threads:
  - problem: C-0114
    key_hypothesis: C-0118
    key_solution: null
    why: "A score-blind reordering of the same proposals can show whether allocation redundancy costs evaluations before we spend another GPU-hour generating candidates."
```

~~~brief
**What changed.** We can now test whether a search batch spends evaluations on similar allocations, using the original scores and no new model runs.

**Question.** In C-0114 (multi-budget compression-search efficiency), 162 of 200 batches improved no memory budget. Could the search have captured a larger share of the available improvements at half the evaluation cost?

**Result.** C-0118 (coverage of distinct feasible allocations) predicts that choosing 25 of 50 proposals to represent different weight, cache and pruning decisions will recover at least 10 percentage points more of the available calibration-score improvement than the strongest simple rival.

**Why we think so.** This is reasoning only. If nearby allocations have similar scores, a feasible representative places a bound on the improvement the search can miss. We do not know yet whether allocation distance predicts scores closely enough. The batch count comes from one historical search.

**What would prove it wrong.** The method recovers no more available improvement than the best of the archived order, random selection and coverage based on memory alone.

**Disagreements.** None recorded. Independent gate review is pending.

**Next.** Replay the 200 batches, reporting each of the ten memory caps separately. The proposed cost is zero GPU-hours and up to two CPU wall-clock hours. A positive result would justify testing live search on fresh proposals.
~~~

~~~research-md
# Finding useful compression allocations with fewer evaluations

## Problem

C-0114 (multi-budget search efficiency) asks why so many evaluations in a long-context model compression search fail to improve its picks. In one Qwen3-8B run, 162 of 200 batches improved no budget, and the eventual target-budget picks appeared in rounds 149–174. Those observations leave two different opportunities: generating better proposals and choosing which proposals deserve a full evaluation. This thread tests the second first because all required scores already exist.

## What is established

A verified paper, *Active Learning for Convolutional Neural Networks: A Core-Set Approach*, gives a precedent for choosing a batch through geometric coverage. A second verified paper, *EvoPress: Accurate Dynamic Model Compression via Evolutionary Search*, reports interactions among compression decisions. Neither establishes that proximity between two allocations predicts their calibration-score difference on Qwen3-8B. No audited experiment has established that mechanism in this thread.

## Current hypotheses

C-0118 (coverage of distinct feasible allocations) is hypothesized. If similar allocations perturb model outputs similarly, evaluating representatives could recover much of the best score available in a batch. Each representative has to fit the deployment cap it serves. The strongest alternative is that memory alone explains any benefit of coverage. Another possibility is that most batches simply contain no better proposal.

The proposed replay compares 25 complete evaluations per 50-proposal batch against archived order, random selection and memory-only coverage. A gain of at least 10 percentage points in the fraction of available improvement recovered would warrant a live test. Matching or losing to the best rival would defeat the archive prediction.

## Tried and dropped

The project already used a four-axis surrogate to generate stage-two proposals and previously explored predicting missing combinations of weight and cache settings. The present test keeps each proposed allocation intact and changes which ones receive evaluations. No new method has been killed in this iteration.

## Open questions and next step

We do not know yet whether allocation distance is informative or whether the original proposal order already captures the good configurations. The cheapest check uses one archived trajectory, ten hard memory caps and zero GPU-hours. Its result will describe that trajectory. Demonstrating a faster online search would require fresh proposals. Demonstrating better model decisions would additionally require locked picks, fresh benchmark items, and per-task checks of outputs and logits against both baselines.
~~~

The experiment uses existing complete scores to test one decision that can change the research direction. The next stage should analyze the replay once its results arrive. [INFER]

```vote
next: A
focus: [C-0118]
reason: "Test whether covering distinct feasible allocations recovers more calibration improvement at equal cost across 200 logged batches before funding a fresh compression search."
est_cost_gpu_h: 0
unresolved_fatal: []
kill: []
park: []
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: normal
escalate: false
escalate_reason: ""
```