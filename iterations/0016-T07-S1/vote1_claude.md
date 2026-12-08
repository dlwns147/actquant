My experiment E-0013 is queued/running; inbox empty. Rest of thread work done; S8 waits on it. Room is 24 but nothing more to design for C-0038 until results arrive.

Reasoning:
- The S1 stage for C-0038 (the hypothesis that uniformly sampled configurations beat the knapsack at the 5.155 and 5.762 GiB budgets) ended with E-0013 preregistered and locked. E-0013 is the paired uniform-sample test with a timing smoke test first.
- E-0013 is this thread's only pending experiment. The inbox is empty, so S8 is valid under the "mine_pending" guard.
- No other discriminating experiment for C-0038 is worth designing before E-0013 reports. Its smoke test decides n (15, 20 or 30 per budget) and whether the design fits the 64 GPU-hour cap.
- S3 (refining the hypothesis) would add little. The claim is already sharply falsifiable, and the rivals are folded into E-0013.
- Nothing has a fatal flaw open. No kill, park or split.

```vote
next: S8
focus: [C-0038]
reason: "Wait for and analyze E-0013 (uniform sample of memory-feasible Qwen3-8B 16K configurations vs the knapsack at 5.155 and 5.762 GiB). It is the only test of C-0038 (small pool plus noise hid winners), and nothing else for this claim is worth designing before its timing smoke test and results arrive."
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