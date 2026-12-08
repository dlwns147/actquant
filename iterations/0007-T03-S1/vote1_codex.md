Calibration passed, and the preregistration for E-0004 (the CPU-only reanalysis of repeated questions) matches its lock. [OBS:STATE.yaml] [OBS:experiment/prereg.lock] [OBS:experiment/prereg.md]  
I vote for S7 to test C-0031 (the hypothesis that repeated questions made the archived confidence interval too narrow). Reproducing the archived comparison first, then resampling all occurrences of each question together while preserving the score and task weights, isolates the effect of query dependence. [INFER]

```vote
next: S7
focus: [C-0031]
reason: "Run E-0004 to test whether the 95% confidence interval for knapsack’s advantage over the prose-selected configuration includes zero at 5.155 GiB when repeated questions are sampled together. Positive lower bounds at both 5.155 and 5.762 GiB would refute C-0031."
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