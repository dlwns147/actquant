```queue
threads:
  - id: main
    priority: normal
    action: keep
    reason: "Main runs E-0012 (the shuffle-stability measurement that thread T11 needs) and holds the retrieval-mechanism claims C-0043 and C-0054 to C-0056. Its next iterations should turn those into new search metrics or search methods, which the PI ranks above more diagnostics, so normal priority fits."
  - id: T01
    priority: low
    action: keep
    reason: "Its experiment E-0002 is already running, so testing whether a constant label-preference offset explains the knapsack's TREC coarse gain costs almost nothing more. But TREC has no fresh items left, so the answer cannot change the prospective verdict, and it stays low."
  - id: T02
    priority: low
    action: stop
    reason: "The PI cancelled its only experiment, E-0008. Its question, whether compression improves the within-class-pair ordering of TREC coarse questions, is the alternative to thread T01's offset hypothesis, and T01's split-half test on the running E-0002 outputs already measures that ordering."
  - id: T03
    priority: low
    action: keep
    reason: "E-0004 is finished and passed audit: resampling repeated questions together still leaves the knapsack ahead of s0le at both budgets, which contradicts the registered prediction at 5.155 GiB. Only the zero-cost interpretation step is left, and after that the thread can end."
  - id: T04
    priority: low
    action: keep
    reason: "Keep it paused. The PI cancelled its 26 to 42 GPU-hour run and has not yet ruled whether re-quantizing the unchanged knapsack allocation is allowed. Calibration-draw noise only becomes decision-relevant once a new metric or method has a verdict that needs a noise floor."
  - id: T05
    priority: normal
    action: keep
    reason: "E-0003 is finished and audited. It found that re-running the archived stage-2 search with the same seed reproduces only 4 of the 50 first-round candidates, so a search's outcome may depend on run-to-run noise. That matters for every comparison of search methods, and the zero-cost interpretation step is next."
  - id: T06
    priority: low
    action: stop
    reason: "The PI cancelled its experiment E-0005 and ruled that 'lower key bits predict retrieval loss' is a monotone heuristic, not a metric. Retrieval failure mechanisms are now handled in main's derived hypotheses C-0043 and C-0054 to C-0056, so this thread duplicates them."
  - id: T07
    priority: high
    action: keep
    reason: "The PI specifically asked for E-0013, which is running: it compares uniformly sampled feasible configurations against the knapsack on fresh items. Its result directly sets how hard the knapsack is to beat, which decides how much effort any new search method should get."
  - id: T08
    priority: normal
    action: keep
    reason: "E-0009 is running. If precision thresholds for each module do exist, they would give a search method a structural constraint grounded in theory, so the thread is more than a diagnostic. Its GPU cost is still pending a timing run."
  - id: T09
    priority: low
    action: low
    reason: "E-0014 is a zero-GPU archive analysis asking whether the knapsack's advantage comes from fixing mistakes made by the FP16 (16-bit) model. That is a diagnostic, not a new metric or method, and the PI ranks diagnostic threads below metric and method threads."
  - id: T10
    priority: high
    action: keep
    reason: "C-0039 is one of the two benchmark-free search metrics the PI asked to develop with a GPU proof of concept: error energy along the directions that separate the model's top token from its competitors. E-0011 is running and E-0018 is queued behind it, so this is a main candidate for the charter goal."
  - id: T11
    priority: high
    action: keep
    reason: "C-0042 is the other benchmark-free search metric the PI named: whether a configuration gives the same answer when the input order is shuffled in ways that do not change the correct answer. Its measurement E-0012 is running and three follow-up experiments are queued behind it."
```

Correction to the block above: for T09, `action: low` is a typo. It should read `priority: low` with `action: keep`. Corrected entry:

```queue
threads:
  - id: T09
    priority: low
    action: keep
    reason: "E-0014 is a zero-GPU archive analysis asking whether the knapsack's advantage comes from fixing mistakes made by the FP16 (16-bit) model. That is a diagnostic, not a new metric or method, and the PI ranks diagnostic threads below metric and method threads."
```

I gave every thread a priority and an action, mostly from `threads.yaml` and the PI's newest rules in `process/directives.md`. The latest rule ranks threads that develop new search metrics or search methods above diagnostic threads.

- **Stop T02 and T06.** The PI cancelled both of their experiments. T02's question is already answered by T01's running experiment. T06's claim was ruled a heuristic rather than a metric, and main's retrieval hypotheses now cover it.
- **Lower T09 to low.** It is a diagnostic, not a metric or method.
- **Keep the metric and method threads high.** These are T10 and T11, the two metrics the PI named, and T07, the uniform-sample test against the knapsack.
- **No other changes.** T01, T03 and T05 only need cheap follow-up work. T04 stays paused until the PI rules whether re-quantizing the knapsack allocation is allowed.

The first block has a typo for T09. If the engine reads only one block, the second block carries the correct T09 entry.