The strongest lead is that useful proposals concentrate just below deployment memory caps. In E-0034 (the half-batch compression-search replay), one shared shortlist of 25 out of 50 proposals recovered all available calibration gain in an exploratory analysis of one Qwen3-8B trajectory. The replay failed its formal audit, and the proposal generator already favored a predicted frontier. Separate archived trajectories make a frozen check possible at zero GPU-hours. [OBS:prev/synthesis.md] [OBS:experiment/audit.json] [OBS:experiment/prereg.md] [INFER]

## Analysis

C-0114 (multi-budget compression-search efficiency) asks which complete evaluations are worth buying when jointly choosing weight precision, key/value cache precision and grouping, and cache pruning. C-0133 (full archived gain from cap proximity) gives a concrete baseline: rank each proposal by its smallest nonnegative memory gap to any deployment cap it fits. The exploratory rule captured the best feasible proposal in all 39 productive cap–round combinations on the discovery trajectory. Historical score rank, the strongest registered rival overall, recovered 70.34% of the full-batch gain at the same 25-of-50 allowance. It already recovered 100% at both target caps, 5.155 and 5.762 GiB, on that run. The discovery trace therefore has room for comparison across the other caps, and a ceiling at the two target caps. [OBS:knowledge/claims.jsonl] [OBS:prev/synthesis.md] [OBS:experiment/results/summary.json] [INFER]

The Llama-3.1-8B `eps_moo4_keep` history contains 199 logged 50-proposal rounds under the same acquisition family. The Qwen3-8B `elites_genome` history contains 200 logged rounds under a different proposal space and acquisition family, with 10,476 total evaluations including seed rows. The first trace checks transfer across models under a similar generator. The second checks transfer across search procedures on the same model, although it also changes the proposal space. Both histories record seed 0. I inspected their metadata, and compatibility of the exact caps, score protocols, and append boundaries still needs validation before replay. [OBS:/login2-data/leesangjun/SJ/actquant/search/save/awq_table/bo3/Llama-3.1-8B-Instruct_eps_moo4_keep/iter_history.json] [OBS:/login2-data/leesangjun/SJ/actquant/search/save/awq_table/bo3/Qwen3-8B_elites_genome/iter_history.json] [INFER]

The project already implemented greedy hypervolume improvement over separate resource axes. A batch method has room to contribute if optimizing gain at the actual deployment caps beats that acquisition and the byte-only rule at equal evaluations. A fixed replay can screen shortlist policies. A live comparison would measure how each policy changes the next batch when it learns only from its own full evaluations. Locked picks would then need fresh benchmark judgments against grid and knapsack at equal memory. [OBS:/login2-data/leesangjun/SJ/actquant/search/tests/elite_search.py] [OBS:knowledge/graveyard.jsonl] [OBS:CHARTER.md] [INFER]

## Open questions

- **Does the memory signal survive a different generator?** The cheapest check is a frozen replay of the same shared shortlist rule on both metadata-checked archives. An advantage confined to the acquisition family that produced the discovery trace would narrow where teams should use the rule. [INFER]
- **Does placement add information at identical memory?** Count exact-byte pairs whose allocation distances differ before opening their scores. Sparse overlap would leave the placement hypothesis unresolved. [INFER]

## Ranked shortlist

1. **Cap proximity across proposal generators.** Establish whether the strongest simple rule transfers before judging a more expensive policy. [INFER]
2. **Allocation locality at equal bytes.** Test whether historical incumbents carry useful placement information after controlling for exact memory. [INFER]
3. **Batch improvement at deployment caps.** Spend each evaluation on its marginal benefit across the caps the candidate fits. [INFER]
4. **One-edit repair from the next larger cap.** Test a different way to generate feasible candidates when a tight-cap pool has little useful variation. [SPEC]

## Knowledge updates

```candidates
- name: cap-proximity-across-generators
  kind: hypothesis
  source: anomaly
  statement: "For joint weight, key/value cache, and pruning search, a shared 25-of-50 shortlist ranked by the smallest nonnegative gap to any cap it fits recovers more incumbent improvement than equal-count historical score ranking across distinct proposal generators."
  mechanism: "Near-cap proposals can retain more precision or channels, so their favorable calibration-score tail can be denser even when precision placement varies. The effect can also arise from frontier-biased proposal generation, as the exploratory result in C-0133 (full archived gain from cap proximity) may reflect. [OBS:prev/synthesis.md] [SPEC]"
  rival: "If frontier-biased generation accounts for the effect, changing the generator removes the positive difference in pooled recovery percentage points against historical score rank. Exact uniform recovery provides a second control."
  outside_decision: "Teams building long-context compression searches would use exact cap slack as a cheap screening rule if it transfers, or keep generator-specific score ranking if it does not."
  closest_work: "arXiv:2605.00649, Model Compression with Exact Budget Constraints via Riemannian Manifolds, studies exact feasibility and demonstrates under-budget optima on synthetic instances. It leaves open whether slack ranks improving intact joint allocations across proposal generators. The nearest project precedent is the logged surrogate-guided product search."
  cheapest_test: "Replay one shared shortlist per batch on the archived Llama same-family search and Qwen alternative-generator search after boundary and score-protocol checks. Compare pooled and per-cap gain against 25-proposal historical score rank and exact uniform selection, using only prior rounds for ranking. Zero GPU-hours."
- name: allocation-locality-at-equal-bytes
  kind: hypothesis
  source: practice
  statement: "Among same-batch joint compression proposals that occupy exactly the same bytes, proposals closer in changed settings to a previously evaluated incumbent for an eligible cap achieve greater incumbent improvement than their more distant matches."
  mechanism: "At fixed memory, retaining more of a good incumbent's precision placements preserves more of its joint weight, cache, and pruning choices. That can preserve the attention and residual computations those choices jointly support. [SPEC]"
  rival: "If total memory and the entering incumbent explain the apparent locality effect, swapping nearer and farther proposals within exact-byte pairs leaves recovered gain unchanged in expectation. The hypothesis predicts a positive gain difference at the same evaluation count."
  outside_decision: "Compression-search developers would retain full allocation identities for local proposal ranking if placement carries a repeatable signal. Otherwise, they could use a byte-based ranking without maintaining incumbent neighborhoods."
  closest_work: "arXiv:1902.00448, Combinatorial Bayesian Optimization using the Graph Cartesian Product, models smoothness on a graph of discrete settings. The open question is whether locality predicts actual record gains after exact byte matching. The nearest project precedent is the exploratory incumbent-distance shortlist, which allowed memory distance to vary."
  cheapest_test: "Find exact-byte pairs of proposals with different incumbent distances on the separate archived trajectories. Compare a fixed shortlist that prefers the nearer proposal with the same shortlist using a score-blind tie-break. Keep one shared 25-slot allowance and report unsupported caps. Zero GPU-hours."
- name: batch-gain-at-deployment-caps
  kind: solution
  source: practice
  statement: "Selecting a shared batch by expected marginal incumbent gain at the actual deployment caps recovers more measured calibration gain than selecting the highest-ranked proposals one at a time."
  mechanism: "For each joint draw of complete candidate scores, sum the best positive relative incumbent gain in the batch at each cap, counting a candidate only where it fits. A second proposal that would produce the same improvement contributes less than the first. The expected set objective is monotone submodular, so greedy selection guarantees at least 1 minus 1/e of the forecast objective under a fixed count. [INFER]"
  rival: "If cap overlap rarely makes high-ranked proposals redundant, or the forecast misidentifies which caps they can improve, cap proximity or the same forecast's singleton ranking ties or beats the batch rule on realized recovery percentage points."
  outside_decision: "Teams producing several deployment sizes from one compression run would share a single batch optimized for those sizes if it improves equal-count recovery. If it ties, they would retain the simpler ranking."
  closest_work: "arXiv:2006.05078, Differentiable Expected Hypervolume Improvement for Parallel Multi-Objective Bayesian Optimization, establishes joint batch hypervolume acquisition. arXiv:2605.28746, Preference-Shaped Expected Hypervolume and R2 Improvement: Exact Computation and Monotonicity, is a precedent for weighting improvements by preferences. The nearest project implementation already uses greedy hypervolume improvement over separate resource axes. The proposed change is to put all utility at the hard deployment caps and compare on identical forecasts."
  cheapest_test: "On a compatible archived trace with headroom below 100% recovery, compare the 25-slot rule with cap proximity, same-forecast singleton rank, and the existing resource-axis acquisition using past-round data only. Kill the method if it gives no gain over the strongest rival. Zero GPU-hours."
- name: one-edit-repair-from-larger-cap
  kind: solution
  source: literature
  statement: "For a tight deployment cap, repairing strong, previously evaluated allocations from the next larger cap with one legal setting change yields better feasible proposals than mutating tight-cap incumbents at comparable memory."
  mechanism: "An allocation that fits the larger cap can carry a useful joint placement that tight-cap proposals have yet to reach. Enumerating its one-setting neighbors with the exact memory calculator finds the feasible repairs of minimum edit distance whenever such a neighbor exists. Keeping the other settings intact may preserve the parent's useful joint behavior. [INFER] [SPEC]"
  rival: "If a high-quality parent depends on the capacity removed by the repair, feasible mutations from tight-cap incumbents match or beat repaired candidates in recovered gain at the same evaluation count and memory."
  outside_decision: "Teams searching neighboring deployment sizes would use their own measured larger-cap configurations as parents for tighter sizes if the advantage survives a memory-matched comparison. Otherwise, they would keep generating from incumbents at each cap."
  closest_work: "arXiv:2410.14649, EvoPress: Accurate Dynamic Model Compression via Evolutionary Search, swaps bitwidths between equal-sized projections. arXiv:2203.13877, Focused Jump-and-Repair Constraint Handling for Fixed-Parameter Tractable Graph Problems Closed Under Induced Subgraphs, gives a discrete repair precedent for graph problems. The nearest project attempt was an unrestricted genome search that lost to product search. The proposed comparison isolates one-edit transfer between neighboring caps."
  cheapest_test: "First count and replay already scored one-edit neighbors of eligible larger-cap parents with equal-byte controls, at zero GPU-hours. If archive support is sparse, compare equal batches of newly repaired and directly feasible proposals. About 1 GPU-hour of full calibration for 200 evaluations is a rough extrapolation from recorded product-search throughput, before startup."
```

The closest literature establishes exact-budget optimization, discrete locality, and joint batch acquisition. It leaves open whether any of those mechanisms improves equal-count search for intact weight, cache, and pruning allocations after controlling for unused memory. [FACT:arXiv:2605.00649] [FACT:arXiv:1902.00448] [FACT:arXiv:2006.05078] [FACT:arXiv:2605.28746] [INFER] [Exact-budget optimization](https://arxiv.org/abs/2605.00649), [discrete locality](https://arxiv.org/abs/1902.00448), [joint batch acquisition](https://arxiv.org/abs/2006.05078), [preference-shaped improvement](https://arxiv.org/abs/2605.28746).

EvoPress already makes budget-preserving precision moves, and focused jump-and-repair already uses infeasible intermediates in graph optimization. The open comparison is whether one legal edit to a strong larger-cap compression allocation improves the candidate pool at the tighter cap. [FACT:arXiv:2410.14649] [FACT:arXiv:2203.13877] [INFER] [EvoPress](https://arxiv.org/abs/2410.14649), [Focused Jump-and-Repair](https://arxiv.org/abs/2203.13877).

```refs-jsonl
{"id":"arXiv:2605.00649","title":"Model Compression with Exact Budget Constraints via Riemannian Manifolds"}
{"id":"arXiv:1902.00448","title":"Combinatorial Bayesian Optimization using the Graph Cartesian Product"}
{"id":"arXiv:2006.05078","title":"Differentiable Expected Hypervolume Improvement for Parallel Multi-Objective Bayesian Optimization"}
{"id":"arXiv:2605.28746","title":"Preference-Shaped Expected Hypervolume and R2 Improvement: Exact Computation and Monotonicity"}
{"id":"arXiv:2410.14649","title":"EvoPress: Accurate Dynamic Model Compression via Evolutionary Search"}
{"id":"arXiv:2203.13877","title":"Focused Jump-and-Repair Constraint Handling for Fixed-Parameter Tractable Graph Problems Closed Under Induced Subgraphs"}
```

```searches-jsonl
{"query":"mixed precision neural network compression exact size budget slack boundary performance Pareto frontier EvoPress APQ KVTuner quantization evolutionary","where":"web","purpose":"Find a compression precedent for the cap-proximity and repair candidates.","found":[{"id":"arXiv:2410.14649","title":"EvoPress: Accurate Dynamic Model Compression via Evolutionary Search","relevance":"high","note":"Evolves nonuniform precision allocations under a resource constraint."}],"conclusion":"EvoPress is a strong mutation precedent. The search did not locate a test of slack-only shortlist transfer."}
{"query":"modeling algorithm performance search extreme lower tails mean ranking black box optimization CEM expected improvement extreme quantile sequential optimization","where":"web","purpose":"Check the distinction between favorable score tails and mean ranking.","found":[{"id":"arXiv:2402.01277","title":"A divergence-based condition to ensure quantile improvement in black-box global optimization","relevance":"partial","note":"Analyzes expected and quantile improvement in general black-box search."}],"conclusion":"The quantile principle is known. The direction of the association between unused bytes and incumbent improvement still needs measurement."}
{"query":"batch expected hypervolume improvement deterministic known objective exact constraints discrete reference points submodular Daulton expected hypervolume improvement batch","where":"web","purpose":"Identify the closest joint batch acquisition and its optimizer.","found":[{"id":"arXiv:2006.05078","title":"Differentiable Expected Hypervolume Improvement for Parallel Multi-Objective Bayesian Optimization","relevance":"high","note":"Computes joint expected hypervolume improvement for a parallel batch."},{"id":"arXiv:2310.20708","title":"Unexpected Improvements to Expected Improvement for Bayesian Optimization","relevance":"partial","note":"Studies acquisition optimization and discusses greedy optimization of submodular batch acquisitions."}],"conclusion":"Joint batch gain and greedy optimization are established precedents. The empirical delta is the finite deployment-cap objective."}
{"query":"categorical Bayesian optimization allocation equal cost slices constrained graph kernel CoCaBO COMBO feasibility subgraph","where":"web","purpose":"Check prior work on locality within equal-memory allocations.","found":[{"id":"arXiv:1902.00448","title":"Combinatorial Bayesian Optimization using the Graph Cartesian Product","relevance":"high","note":"Uses graph distance to model smoothness over discrete assignments."},{"id":"arXiv:1906.08878","title":"Bayesian Optimisation over Multiple Continuous and Categorical Inputs","relevance":"partial","note":"Shares surrogate information across categorical and continuous inputs."}],"conclusion":"Categorical locality is established. Neither result measures its incremental value at equal memory in joint compression."}
{"query":"Model Compression with Exact Budget Constraints via Riemannian Manifolds 2605.00649","where":"web","purpose":"Verify the closest exact-budget compression precedent.","found":[{"id":"arXiv:2605.00649","title":"Model Compression with Exact Budget Constraints via Riemannian Manifolds","relevance":"high","note":"Uses a differentiable relaxation and discrete feasibility enforcement, with a slack variant for under-budget optima."}],"conclusion":"Exact feasibility and under-budget optima are established. The paper leaves open the value of unused memory as a predictor of record gain."}
{"query":"On the Number of Active Solutions at the Efficient Frontier constraint methods evolutionary multiobjective epsilon constraint discrete budget AUGMECON paper","where":"web","purpose":"Check exact-cap optimization under epsilon-constraint terminology.","found":[{"id":"doi:10.1016/j.amc.2009.03.037","title":"Effective implementation of the ε-constraint method in Multi-Objective Mathematical Programming problems","relevance":"partial","note":"Studies constrained Pareto enumeration in mathematical programming."}],"conclusion":"Solving at specified constraints is established. This result does not address buying one shared batch of expensive full evaluations."}
{"query":"Hypervolume Improvement Discrete Reference Point distribution Bayesian optimization preference weighted hypervolume expected improvement discrete budgets Daulton qEHVI","where":"web","purpose":"Check whether preference-shaped acquisition already covers the batch objective.","found":[{"id":"arXiv:2605.28746","title":"Preference-Shaped Expected Hypervolume and R2 Improvement: Exact Computation and Monotonicity","relevance":"high","note":"Analyzes weighted improvement and finite-sum preference indicators."}],"conclusion":"Weighting improvement by target preferences is established. The proposed contribution is an empirical comparison at fixed deployment caps."}
{"query":"Bergstra Algorithms for Hyper-Parameter Optimization tree structured parzen estimator expected improvement lower tail paper","where":"web","purpose":"Check a historical precedent for modeling promising tails rather than mean scores.","found":[{"id":"arXiv:2304.11127","title":"Tree-Structured Parzen Estimator: Understanding Its Algorithm Components and Their Roles for Better Empirical Performance","relevance":"partial","note":"Studies density-based expected improvement in hyperparameter optimization."}],"conclusion":"Tail-aware search is established and does not explain the archive's cap-slack dependence on its own."}
{"query":"mixed precision quantization constrained evolutionary search repair infeasible candidate mutation budget repair closest Hamming compression quantization neural network EvoPress","where":"web","purpose":"Look for compression-specific one-edit repair and its strongest rival.","found":[{"id":"arXiv:2410.14649","title":"EvoPress: Accurate Dynamic Model Compression via Evolutionary Search","relevance":"high","note":"Its quantization method exchanges precision between projections with the same number of weights."},{"id":"arXiv:2612.03270","title":"Where Compression Hurts: Function-Space Sensitivity for Mixed-Precision Neural Network Quantization","relevance":"partial","note":"Studies a sensitivity surrogate and exact-budget allocation rather than transferring a larger-cap parent."}],"conclusion":"Budget-preserving neighborhood search is the direct compression baseline. The search did not locate a matched test of minimum-edit transfer from a larger cap."}
{"query":"constraint handling evolutionary algorithm nearest feasible solution minimum Hamming repair combinatorial black box optimization repair operator knapsack feasibility projection","where":"web","purpose":"Check whether the proposed operator is known as constraint repair.","found":[{"id":"arXiv:2203.13877","title":"Focused Jump-and-Repair Constraint Handling for Fixed-Parameter Tractable Graph Problems Closed Under Induced Subgraphs","relevance":"high","note":"Repairs infeasible offspring in discrete graph optimization."}],"conclusion":"Discrete repair is established. Whether one-edit cross-cap transfer improves joint compression proposals remains empirical."}
{"query":"Bayesian optimization budgeted expensive black box cost budget accuracy front fixed budgets contextual optimization resource quality Pareto discrete deployment caps acquisition multiple thresholds","where":"web","purpose":"Distinguish deployment caps from budgets on the search itself.","found":[{"id":"arXiv:2111.06537","title":"Multi-Step Budgeted Bayesian Optimization with Unknown Evaluation Costs","relevance":"partial","note":"Constrains the cumulative cost of evaluating black-box candidates."}],"conclusion":"The evaluation-budget setting does not address a single full evaluation contributing to multiple deployment caps."}
{"query":"batch Bayesian optimization submodular sum expected maxima across multiple contexts different tasks joint batch selection knowledge gradient contextual optimization target environments","where":"web","purpose":"Check alternate terminology for shared batch utility across caps.","found":[],"conclusion":"The search did not yield a closer primary precedent than joint expected hypervolume improvement and preference-shaped improvement."}
```

~~~brief
**What changed.** A rule based only on unused memory is now the strongest simple control for deciding which compression proposals to evaluate.

**Question.** Does a proposal’s closeness to a hard memory cap predict useful improvement across search procedures, and does precision placement add information at equal memory?

**Result.** In E-0034 (half-batch compression-search replay), one shared list of 25 proposals per batch recovered 100% of the calibration gain available from all 50 by prioritizing proposals that came closest to a cap they fit. This was one Qwen3-8B trajectory. Ranking by historical scores recovered 70.34% overall and already recovered 100% at the 5.155 and 5.762 gibibyte caps.

**Why we think so.** The memory-cap result is exploratory and the formal replay audit failed. The original generator already favored promising memory and quality combinations. We don’t know yet whether the advantage transfers.

**What would prove it wrong.** The frozen memory rule would fail the transfer test if it lost its recovery advantage over historical score ranking on the separate alternative-generator trace.

**Disagreements.** The second model has yet to rank the candidates.

**Next.** Rank the four candidates, then design the strongest two. Separate stored Qwen and Llama trajectories could support the first comparison at zero graphics processing unit hours if their batch boundaries and memory calculations check out.
~~~

```vote
next: P
focus: [C-0114, C-0133]
reason: "Rank the four candidates for C-0114 (multi-budget compression-search efficiency), then design the strongest two, starting with a frozen zero-GPU transfer test of C-0133 (full archived gain from cap proximity)."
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