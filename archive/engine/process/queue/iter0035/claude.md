The queue has 12 threads. The three metric/method threads that could change the project's direction keep high priority or stay at normal. The diagnostic tickets stay low or paused, in line with the PI's 2026-12-03 directives. I did not read the full claim ledger, only `threads.yaml` and `process/directives.md`.

- **High priority:** T07 and T11 stay high. T07 compares a uniform feasible sample with the knapsack on fresh six-task items, and E-0017 is queued for it. T11 (answer stability under shuffling) has E-0013 and E-0014 running, and their results should settle it cheaply.
- **T10 lowered to normal:** its first test, E-0011, did not match the prediction (0 of 2 budgets). It stays active only to finish the analysis of why, not for new variants.
- **T06 stopped:** its claim (lower key bits predict retrieval loss) is a monotone heuristic. The PI said to restate it as a derived quantity or drop it, and nobody has restated it.
- **T09 lowered to low:** it is a diagnostic about FP16 reference errors, not a new search metric or method.
- **Unchanged:** T01, T03 and T05 stay low and active. T02 and T04 stay paused, and T08 stays stopped.
- **Main:** it keeps normal priority and must propose at least three new theory-derived metrics or methods, each with a falsifier and a minimal GPU proof of concept.

```queue
threads:
  - id: main
    priority: normal
    action: keep
    reason: "The scout must now propose at least three new theory-derived search metrics or methods, as the PI directed, so it keeps running at normal priority."
  - id: T01
    priority: low
    action: keep
    reason: "This diagnostic about a constant class offset failed its audit and the PI said to keep it at low priority."
  - id: T02
    priority: low
    action: keep
    reason: "This within-pair ranking diagnostic is a low-value check and should stay paused while metric and method threads use the slots."
  - id: T03
    priority: low
    action: keep
    reason: "This interval-narrowing diagnostic is cheap and informative about the verdict design but does not propose a new metric, so it stays low."
  - id: T04
    priority: low
    action: keep
    reason: "The calibration-draw question is a diagnostic that can wait, so it stays paused."
  - id: T05
    priority: low
    action: keep
    reason: "The seed near-tie question is a diagnostic and should not take slots from metric and method threads."
  - id: T06
    priority: low
    action: stop
    reason: "The claim that lower key precision predicts retrieval loss is a monotone heuristic that the PI asked to restate as a derived quantity or drop, and nobody has restated it."
  - id: T07
    priority: high
    action: keep
    reason: "Comparing a uniform feasible sample with the knapsack on fresh six-task items could decide whether the search is selecting anything real, and its experiment is already queued."
  - id: T08
    priority: normal
    action: stop
    reason: "Module precision thresholds are hand-set, and the PI directed that this thread be stopped."
  - id: T09
    priority: low
    action: keep
    reason: "Whether compression corrects FP16 reference errors is a diagnostic rather than a new metric or method, so it drops to low priority."
  - id: T10
    priority: normal
    action: keep
    reason: "Its first experiment E-0011 missed the prediction at both budgets, so it should only finish explaining why before any new variant is proposed."
  - id: T11
    priority: high
    action: keep
    reason: "Two experiments on answer stability under shuffling are still running, and their results will show cheaply whether this metric idea survives."
```