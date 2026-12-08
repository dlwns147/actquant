[OBS:STATE.yaml] Calibration passed. The synthesis was rejected twice, and the PI review is recorded as non-blocking. [OBS:experiment/prereg.lock] The SHA-256 digest matches the active E-0001 preregistration.
[OBS:experiment/prereg.md] The design requires shared TREC coarse/fine queries to form one cluster, but the pseudocode draws indices independently by task.
[INFER] Vote S7. First verify on a synthetic shared query that both tasks receive the same bootstrap weight in every replicate. Then inventory fresh items and replay the archived comparisons. A failed check or missing registered input yields an inconclusive result.

```vote
next: S7
focus: [C-0014, C-0022, C-0023]
reason: "[INFER] E-0001 can identify a task with no fresh items or, given complete coverage and paired archives, estimate the margin the joint charter verdict can detect."
est_cost_gpu_h: 0
unresolved_fatal: []
kill: []
park: []
kill_direction: false
exploration_exception: false
calibration_passed: null
escalate: true
escalate_reason: "[OBS:STATE.yaml] Retain the existing non-blocking PI review of the twice-rejected synthesis."
```