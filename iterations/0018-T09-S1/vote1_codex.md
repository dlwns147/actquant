E-0014 (the running archive analysis) already tests whether the knapsack allocation gains accuracy by correcting errors from the uncompressed 16-bit floating-point model (FP16) or by preserving answers that the prose-fidelity allocation loses. [OBS:experiment/prereg.md]  
I vote for S8 because the first unresolved question is which task families have matched outputs from all three models at both target memory budgets. That inventory will identify any missing comparison before a replay is designed. [INFER]

```vote
next: S8
focus: [C-0041]
reason: "C-0041 asks whether the knapsack allocation corrects more FP16 errors than the prose-fidelity allocation. The running archive analysis already tests that prediction, and its inventory will show which families can be evaluated at both budgets."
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