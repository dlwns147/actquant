I vote for S7 (Execute). Calibration passed, and the preregistration for E-0002 (the held-out TREC coarse label-offset test) matches its lock. [OBS:STATE.yaml] [OBS:experiment/prereg.md] [OBS:experiment/prereg.lock]  
C-0024 (a constant class-preference shift explains the knapsack allocation’s accuracy gain over the 16-bit floating-point reference under each fixed label map) remains untested. Fitting offsets on one set of questions and checking accuracy and ordering on the other can distinguish a fixed label preference from question-dependent changes. [OBS:current/synthesis.md] [INFER]  
Archive coverage is unknown. Checking aligned generated answers, complete label scores, and repeat measurements costs zero GPU-hours. If records are missing, the locked test allows up to 3 L40S GPU-hours for recovery after a timed one-question check. [OBS:experiment/prereg.md]

```vote
next: S7
focus: [C-0024]
reason: "Execute E-0002, the locked held-out TREC coarse test of C-0024, to determine whether fixed label preferences explain the knapsack allocation’s accuracy gain over the 16-bit reference. Check archive coverage before spending GPU time."
est_cost_gpu_h: 3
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