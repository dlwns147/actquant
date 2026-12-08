Keep the uniform candidate-pool test at high priority because it directly tests whether the search space contains enough feasible alternatives to challenge knapsack at both target budgets. [OBS:HISTORY.md] Downgrade the projection and shuffle-agreement threads because their initial predictions missed and their follow-ups lack either required data or an independent candidate pool. [OBS:threads.yaml] [OBS:experiment/audit_codex.md] I used the latest experiment states in `STATE.yaml` where they extended the earlier Run info snapshot. [OBS:STATE.yaml]

```queue
threads:
  - id: main
    priority: normal
    action: keep
    reason: "Close out the audited experiments and use the existing verdict outputs to bound how much key-value retrieval contributes to the target-budget gap before spending compute on a retrieval probe. [OBS:HISTORY.md]"
  - id: T01
    priority: low
    action: keep
    reason: "Record the constant class-preference explanation as untested after the held-out offset experiment failed audit and its repair rounds ended. [OBS:HISTORY.md] [OBS:process/directives.md]"
  - id: T02
    priority: low
    action: pause
    reason: "The archived question-classification gain leaves improved class discrimination plausible, and the thread can resume when it has aligned scores for every candidate label under each renaming. [OBS:threads.yaml]"
  - id: T03
    priority: low
    action: keep
    reason: "Close out the audited archive analysis, which found that resampling repeated questions together still left the lower confidence bound above zero at the smaller target budget. [OBS:threads.yaml]"
  - id: T04
    priority: low
    action: pause
    reason: "The effect of the weight-calibration sample remains open, and the cancelled rerun can wait until the observed variation would change a prospective allocation choice. [OBS:threads.yaml] [OBS:process/directives.md] [INFER]"
  - id: T05
    priority: low
    action: pause
    reason: "The audited replay covered only the first search round and failed to reproduce the archived proposals, so a full seed comparison should wait for reproducible replay and measured per-candidate evaluation costs. [OBS:RESEARCH.md]"
  - id: T06
    priority: low
    action: stop
    reason: "Mean key-cache bit width omits which records become confusable, and the main thread already owns the diagnostic that can distinguish key confusion from position preference and copying errors. [OBS:threads.yaml] [OBS:HISTORY.md] [INFER]"
  - id: T07
    priority: high
    action: keep
    reason: "Finish the running uniform sample because the prevalence of allocations that match or beat knapsack on fresh items at both target budgets will determine how much opportunity a new selector has in the current search space. [OBS:STATE.yaml] [OBS:threads.yaml] [INFER]"
  - id: T08
    priority: low
    action: stop
    reason: "The test of hand-set module precision cutoffs failed audit, and the thread has no derived replacement with a distinct prediction. [OBS:HISTORY.md] [OBS:process/directives.md]"
  - id: T09
    priority: normal
    action: keep
    reason: "Finish the running archive analysis because it can show whether knapsack wins by correcting errors made by the 16-bit reference model or by preserving answers that the prose-search allocation loses. [OBS:STATE.yaml] [OBS:threads.yaml]"
  - id: T10
    priority: low
    action: pause
    reason: "The synthetic test missed the predicted error pattern at both targets, and the prose follow-up lacked stored hidden states, so test the premise on matched prose positions before revisiting which competitor tokens matter. [OBS:threads.yaml]"
  - id: T11
    priority: low
    action: pause
    reason: "Shuffle agreement matched the archived winner at only one of four budgets, and the queued test of whether it ranks independent configurations needs the completed uniform sample. [OBS:experiment/audit_codex.md] [OBS:STATE.yaml]"
```