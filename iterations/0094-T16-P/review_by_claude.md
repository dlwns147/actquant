**Gate review of the C-0118 draft (thread T16, stage P)**

The draft proposes a zero-GPU replay of the 200 logged Qwen3-8B search batches. For each batch, it picks 25 of the 50 proposals by cap-feasible Hamming coverage. It compares the calibration-J gain recovered with three rivals: archived order, memory-only coverage and a random subset.

I think the replay is cheap and well sized, but it is poorly aimed. I raise three issues for the owner to act on, plus minor points.

**Novelty.** The core-set paper the draft cites is not the closest prior work. Diversity-aware batch selection under a Lipschitz assumption is a standard topic in batch Bayesian optimization.
- Batched Gaussian Process Bandit Optimization via Determinantal Point Processes (arXiv:1611.04088) picks the first point by acquisition and draws the rest of the batch diversely.
- Batch Bayesian Optimization via Local Penalization (arXiv:1505.08052) rests on the same Lipschitz assumption as the draft's bound and adds local repulsion between batch points.

The draft's "cap-feasible representative" is a small delta on these, not a new mechanism. It is acceptable as a cheap replay, but it should not be called a new search method.

**Significance against the charter.** The charter's success criterion is benchmark wins over the knapsack at equal memory. This replay can only show that a half-cost search reaches J-optimal picks that `s0le` already reaches. `s0le` is the lowest-J archive pick at 10/10 budgets and loses to the knapsack at 5.155 and 5.762 GiB. So the replay is an efficiency result and cannot move the charter goal. That is acceptable for a method-efficiency thread, but it should be said plainly, and the test should measure what efficiency means here.

```verdict
pass: true
rank: [C-0118, "surrogate-ranked top-25 replay (extra rival inside C-0118's replay)"]
issues:
  - id: I1
    issue: "The primary metric is the round-by-round gain relative to the entering incumbent, summed over cells. Only about 38 of 200 rounds have any gain, and early rounds have the largest gains. The sum is therefore dominated by early, easy rounds. It does not measure what the efficiency complaint is about: the picks that matter arrived late (rounds 149-174). A 10-point win could come entirely from the first few rounds and say nothing about the late-stage search."
    counter_proposal: "Keep the replay and metric, but add one required secondary row to the decision rule: the same recovery fraction restricted to rounds 100-200 and to the rounds in which a final s0le pick was first found. Make the win row require the 10-point advantage in both the full-trace and the late-round metric. This costs nothing extra, since it is a different slice of the same output."
    severity: major
    changes: "A win driven only by early rounds would be downgraded from PROMOTE to HOLD. This prevents opening a live-search trial on an effect that does not exist where the waste is."
    replaces: "The single aggregate win row on summed gain over all rounds."
  - id: I2
    issue: "The proposed coverage uses normalized Hamming distance over several hundred coordinates, and the proposals are most likely mutations or crossovers of a few parent configurations. In high dimension, with proposals that close to each other, distances concentrate, so farthest-first selection behaves like a random subset. The draft never checks this precondition, and the Lipschitz bound it states is likely vacuous. The most probable outcome is therefore a tie with random selection, which tells us nothing about whether redundancy exists. A score-blind selector is also a weak test of the hypothesis. If the archived order is already acquisition-ranked, coverage is trading exploitation for diversity and should lose."
    counter_proposal: "Before the main comparison, report two diagnostics already available in the replay data: (a) the spread of pairwise distances within each batch, and (b) whether archived order correlates with J (rank correlation between position in the batch and J). If (b) is strongly positive, add the rival 'top 25 by position in the archived order', and report the 'archived prefix' arm separately as exploitation. Also add one score-aware rival that uses earlier rows only: rank proposals by a k-nearest-neighbor or ridge prediction of J fitted on the rows before the current round, and take the top 25. This is the strongest simple rival and is pure CPU work. It also tests the draft's own premise, that distance predicts score."
    severity: major
    changes: "If distances are concentrated, or the surrogate-ranked rival wins by 10 points or more, the replay shows that redundancy is not the problem and the next step is a better acquisition rule. If coverage wins, the result is no longer explained by a weak rival."
    replaces: "The 'strongest aggregate rival' phrase, which currently picks only among archived order, memory coverage and random."
  - id: I3
    issue: "The ten caps are nested budgets, and one evaluation can serve many caps. The planned primary metric sums gains over the round-cap cells. It lets a single proposal count multiple times and treats the cells as independent although they share the same evaluated configurations. Within the metric, the 5.155 and 5.762 caps that matter for the charter get only 2 of 10 weights. The draft also says that the across-search variance cannot be estimated, so a 10-point threshold on one trajectory has no stated error."
    counter_proposal: "Report the per-cap recovery for 5.155 and 5.762 as co-primary rows next to the pooled one. Give a bootstrap interval by resampling productive rounds, because rounds are the independent unit. Require the win row to hold on both target caps. If one target cap has fewer than 5 productive rounds, declare it uninformative instead of reading a point estimate."
    severity: major
    changes: "A pooled win that is not visible at the two caps the charter cares about would be HOLD, not PROMOTE. A tie with wide intervals would be HOLD, not KILL."
    replaces: "The single pooled kill and win rows without an interval."
  - id: I4
    issue: "The Lipschitz-based statement in the Analysis section is presented as a guarantee worth testing, but the draft itself says it may be vacuous. It adds no decision and could read as theory support when the support is reasoning only."
    counter_proposal: "Either remove it or label it as motivation only, and report the empirical coverage radius against the nearest-neighbor J differences. That correlation, which is available at no cost, is the real test of the Lipschitz assumption."
    severity: minor
  - id: I5
    issue: "The if_true field says teams would prioritize proposals by coverage before paying for evaluations. That is the batch-BO result already known. The claim's value is local to this archive unless it beats a surrogate-ranked selector."
    counter_proposal: "Restate if_true as a conditional on I2's surrogate-ranked rival, or park the claim if it loses."
    severity: minor
endorse: []
```

```searches-jsonl
{"query":"Batched Gaussian Process Bandit Optimization via Determinantal Point Processes arXiv","where":"web","purpose":"Independent search for diversity-based batch selection under Bayesian-optimization terminology, the same mechanism the draft calls coverage.","found":[{"id":"arXiv:1611.04088","title":"Batched Gaussian Process Bandit Optimization via Determinantal Point Processes","relevance":"high","note":"Takes the first batch point by acquisition and selects the remaining points through determinantal point processes for diversity, with regret bounds."}],"conclusion":"Diversity-aware batch selection has direct prior art in batch Bayesian optimization. The draft's cap-feasible Hamming coverage is a small variant, not a new mechanism."}
{"query":"Batch Bayesian Optimization via Local Penalization Gonzalez arXiv 1505.08052","where":"web","purpose":"Check the strongest prior work that rests on the same Lipschitz assumption as the draft's coverage bound.","found":[{"id":"arXiv:1505.08052","title":"Batch Bayesian Optimization via Local Penalization","relevance":"high","note":"Penalizes the acquisition function near already-selected batch points under a Lipschitz assumption, to reduce redundancy within a batch."}],"conclusion":"The Lipschitz-based redundancy reasoning in the draft is established in batch Bayesian optimization. The remaining question is only whether it holds on this archive, which the replay can answer with the surrogate-ranked rival added."}
```