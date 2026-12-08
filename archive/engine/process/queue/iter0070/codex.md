I reviewed all 14 threads against the queue, claim ledger, and experiment records. The random-allocation trial remains the highest priority because it can show whether sampling near the two target memory caps reaches configurations competitive with the knapsack baseline. [OBS:threads.yaml] [OBS:HISTORY.md] [INFER]
The sample-size calculation is worth finishing at normal priority because it can size a future comparison against both baselines, while the causes of search failure remain open. [OBS:experiment/prereg.md] [OBS:research/T13.md] [INFER]
The available records support keeping active work in place and leaving paused and closed threads in their current states. [OBS:threads.yaml] [INFER]

```queue
threads:
  - id: main
    priority: normal
    action: keep
    reason: "Continue scouting for benchmark-independent search methods and check whether archived calibration repeats can inform a controlled follow-up. [OBS:threads.yaml] [INFER]"
  - id: T01
    priority: low
    action: keep
    reason: "Keep the fixed class-preference explanation closed as untested because its experiment failed audit and the project ended the repair work. [OBS:threads.yaml] [OBS:process/directives.md]"
  - id: T02
    priority: low
    action: pause
    reason: "Keep the archived question-classification diagnostic paused because its experiment was cancelled and no new measurements make it consequential for the current search trials. [OBS:threads.yaml] [OBS:process/directives.md] [INFER]"
  - id: T03
    priority: low
    action: keep
    reason: "Keep the repeated-question analysis closed because audited resampling by underlying question left the historical score advantage above zero at both target memory caps. [OBS:knowledge/claims.jsonl]"
  - id: T04
    priority: low
    action: pause
    reason: "Keep the weight-calibration sensitivity diagnostic paused until an archive check identifies usable independent calibration repeats or a prospective comparison makes the question actionable. [OBS:threads.yaml] [INFER]"
  - id: T05
    priority: low
    action: pause
    reason: "Keep the search-seed study paused because the audited replay failed to recover the original first batch and ended before selecting final allocations. [OBS:threads.yaml] [OBS:knowledge/claims.jsonl]"
  - id: T06
    priority: low
    action: keep
    reason: "Keep the key-cache precision study stopped because the proposed average-bit predictor has no derived link to retrieval decisions. [OBS:threads.yaml] [OBS:process/directives.md]"
  - id: T07
    priority: high
    action: keep
    reason: "Finish and audit E-0022 (random sampling near the memory caps) because confirmation on a disjoint set of questions can establish whether the sampled region contains allocations competitive with the knapsack baseline. [OBS:threads.yaml] [OBS:HISTORY.md] [INFER]"
  - id: T08
    priority: normal
    action: keep
    reason: "Keep the module-precision threshold study stopped because its experiment failed audit and a threshold derived from model behavior is still missing. [OBS:process/directives.md] [OBS:threads.yaml]"
  - id: T09
    priority: normal
    action: keep
    reason: "Keep the reference-error correction study closed because too few matched full-precision outputs were available to resolve whether compression systematically corrected reference errors. [OBS:threads.yaml] [OBS:knowledge/graveyard.jsonl]"
  - id: T10
    priority: normal
    action: keep
    reason: "Keep the projected-error metric closed because the prose experiment reported larger error along answer-discriminating directions for the knapsack, contrary to the proposed mechanism. [OBS:knowledge/graveyard.jsonl]"
  - id: T11
    priority: low
    action: keep
    reason: "Keep the shuffle-agreement metric closed because the audited test ranked configurations opposite to benchmark performance at three of four tested memory caps. [OBS:knowledge/claims.jsonl] [OBS:knowledge/graveyard.jsonl]"
  - id: T12
    priority: normal
    action: keep
    reason: "Keep the grid-comparator thread complete because the hard-cap replay established the corrected grid choices and the audited comparison left their score ordering against knapsack unresolved at both caps. [OBS:HISTORY.md] [OBS:knowledge/claims.jsonl]"
  - id: T13
    priority: normal
    action: keep
    reason: "Finish E-0024 (sample-size calculation for a locked method comparison) using the audited baseline variance to estimate how many fresh questions a trial would need at both target memory caps. [OBS:experiment/prereg.md] [INFER]"
```