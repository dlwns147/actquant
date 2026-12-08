Keep the projected-error test and the uniform sampling test at high priority. Together they address two distinct questions: whether a benchmark-free score can recognize a better compression allocation and how often uniform sampling finds one. [INFER] In E-0012 (the answer-shuffling test), agreement predicted the archived winner at only one of four memory budgets across three prompt-generation seeds, against a prediction of all four. [OBS:experiment/exec_report.md] The first audit failed, so pause the dependent shuffle experiments while the main thread resolves the audit and records the verdict. [OBS:experiment/audit_codex.md] [INFER]

```queue
threads:
  - id: main
    priority: high
    action: keep
    reason: "The main thread can resolve the shuffle-test audit and determine whether three queued follow-ups should proceed, using outputs already collected. [OBS:STATE.yaml] [INFER]"
  - id: T01
    priority: low
    action: keep
    reason: "The running question-classification test can show whether a fixed shift in label preference explains the compressed model’s accuracy gain, but its conclusion applies to one task. [OBS:threads.yaml] [INFER]"
  - id: T02
    priority: low
    action: pause
    reason: "The running label-preference test already checks whether compression changes the ordering of questions within class pairs, so its results should establish whether a separate ranking test is needed. [OBS:threads.yaml] [INFER]"
  - id: T03
    priority: low
    action: keep
    reason: "The audited analysis found that grouping repeated questions left the knapsack advantage above zero at both target budgets, so the thread can record the failed prediction without another run. [OBS:threads.yaml] [INFER]"
  - id: T04
    priority: low
    action: pause
    reason: "Repeating quantization with different calibration samples would measure uncertainty in the archived comparison, but it requires fresh benchmark runs and would leave the choice of search method open. [OBS:threads.yaml] [INFER]"
  - id: T05
    priority: normal
    action: keep
    reason: "The recorded replay using the original random seed recovered only four of fifty first-round candidates, so checking reproducibility comes before interpreting differences across seeds as evidence about search. [OBS:threads.yaml] [INFER]"
  - id: T06
    priority: low
    action: pause
    reason: "Average attention-key precision remains a heuristic for retrieval accuracy, and the thread has yet to derive a search score that accounts for how key errors change retrieval decisions. [OBS:threads.yaml] [OBS:process/directives.md] [INFER]"
  - id: T07
    priority: high
    action: keep
    reason: "Sampling memory-feasible allocations uniformly on the same fresh questions tests whether configurations matching the knapsack are common enough for random search to find them. [OBS:threads.yaml] [INFER]"
  - id: T08
    priority: normal
    action: keep
    reason: "The running equal-memory test can distinguish a sharp module-specific precision cutoff from a gradual increase in errors, provided the calibration prompts produce enough wrong answers. [OBS:threads.yaml] [INFER]"
  - id: T09
    priority: normal
    action: keep
    reason: "Aligned archived answers offer a low-cost way to distinguish two explanations for the knapsack advantage across tasks, correcting full-precision errors or preserving correct answers that the search-selected allocation loses. [OBS:threads.yaml] [INFER]"
  - id: T10
    priority: high
    action: keep
    reason: "Measuring compression error along directions that distinguish likely next tokens directly tests a benchmark-free search score, and the parent result determines whether substituting alternative tokens is worth testing. [OBS:threads.yaml] [INFER]"
  - id: T11
    priority: low
    action: pause
    reason: "The observed shuffle-agreement ranking meets its preregistered falsifier, so dependent experiments should wait for the main thread’s audit verdict before consuming resources. [OBS:experiment/prereg.md] [OBS:experiment/exec_report.md] [INFER]"
```