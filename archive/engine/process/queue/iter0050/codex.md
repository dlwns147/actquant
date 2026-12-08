Give high priority to T12’s CPU check of the grid memory cap and T07’s preparation of the random-allocation test. The grid recount could change the baseline for every prospective comparison, but it still needs verification against the original grid candidates and byte accounting. [OBS:knowledge/claims.jsonl] [INFER] E-0020, the near-cap random-allocation test, collected no scores because its frozen six-task panel was missing. Build and verify the panel as an explicit dependency before assigning GPU time, and interpret the eventual winner counts as prevalence estimates for the sampled memory band. [OBS:experiment/exec_report.md] [OBS:experiment/prereg.md] [INFER]

```queue
threads:
  - id: main
    priority: normal
    action: keep
    reason: "Keep scouting benchmark-free search methods and make complete answer scoring the next check on whether the synthetic lookup lead survives differences in answer openings. [OBS:threads.yaml] [INFER]"
  - id: T01
    priority: low
    action: keep
    reason: "Leave the constant class-preference diagnostic closed because its only experiment failed audit and the project record rules out another fix round. [OBS:threads.yaml] [OBS:process/directives.md]"
  - id: T02
    priority: low
    action: pause
    reason: "Defer the TREC class-ranking diagnostic because its run was cancelled and the archive has no verified fresh TREC question clusters for a prospective verdict. [OBS:threads.yaml] [OBS:process/directives.md] [INFER]"
  - id: T03
    priority: low
    action: keep
    reason: "Leave the repeated-question diagnostic closed because the audited cluster bootstrap preserved the positive historical lower bounds for the knapsack at both target budgets. [OBS:threads.yaml]"
  - id: T04
    priority: low
    action: pause
    reason: "Defer the cancelled calibration-draw study because it requires re-quantization and benchmark runs while archived replay feasibility remains unverified. [OBS:threads.yaml] [OBS:process/directives.md] [INFER]"
  - id: T05
    priority: low
    action: pause
    reason: "Pause the search-seed study until a short fixed-seed replay can distinguish execution variability from seed effects, because the audited feasibility run missed the archived first batch and never reached final selection. [OBS:threads.yaml] [OBS:knowledge/claims.jsonl] [INFER]"
  - id: T06
    priority: low
    action: keep
    reason: "Leave the key-bit predictor stopped because the proposed average-bit comparison remains a heuristic and the record has no derived replacement for it. [OBS:threads.yaml] [OBS:process/directives.md]"
  - id: T07
    priority: high
    action: keep
    reason: "Prepare and verify the missing six-task panel and check the sampler on CPU before launching the test, because the first near-cap random-allocation scores can show whether benchmark-free selection has headroom over the knapsack. [OBS:experiment/exec_report.md] [OBS:experiment/prereg.md] [INFER]"
  - id: T08
    priority: low
    action: keep
    reason: "Leave the module-threshold diagnostic stopped because its audit failed and the proposed cutoffs had no derived basis. [OBS:threads.yaml] [OBS:process/directives.md]"
  - id: T09
    priority: normal
    action: keep
    reason: "Check for aligned archived predictions from all three models first, because existing outputs could show without GPU time whether the knapsack gains by correcting 16-bit reference errors outside TREC coarse. [OBS:threads.yaml] [INFER]"
  - id: T10
    priority: normal
    action: keep
    reason: "Keep the single position-aligned prose test at normal priority because it directly tests the projected-error prediction while archived next-token margin errors already weigh against it. [OBS:threads.yaml] [OBS:knowledge/claims.jsonl] [INFER]"
  - id: T11
    priority: low
    action: keep
    reason: "Leave the shuffle-agreement thread closed because the audited synthetic probe met its preregistered falsifier and the follow-up showed that part of the readout tracked answer openings. [OBS:threads.yaml]"
  - id: T12
    priority: high
    action: keep
    reason: "Recompute the original grid candidates' memory on CPU and apply the original selection rule under the exact byte caps, because the reported overspend could invalidate the archived grid picks for every prospective comparison. [OBS:knowledge/claims.jsonl] [INFER]"
```