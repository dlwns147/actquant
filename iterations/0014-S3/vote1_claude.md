The current synthesis proposes nine new explanations for C-0011, the open question of whether a candidate pool built without the knapsack contains a configuration that beats both the knapsack and grid baselines at 5.155 and 5.762 GiB. Several of the most important checks need no GPU time and could remove whole hypotheses, so the next stage should be S1 (Diagnose).

- **First check:** a byte audit for C-0037 (memory miscounting). If configurations were counted wrongly, every comparison is invalid.
- **Archive reads, also zero-GPU:**
  - the FP16-overlap read for C-0041 (compression correcting errors made by the 16-bit reference);
  - json_kv's share of the gap at the target budgets, which tells us whether the retrieval hypotheses C-0043 and C-0044 matter there;
  - a count of greedy stop decisions made after a correct partial answer, for C-0045 (early stopping);
  - a panel re-score for C-0036.
- **Why not more S3 work:** another round of hypothesis generation would add little until these results exist.
- **Why not S4:** no hypothesis is `supported` yet.
- **No GPU probe yet:** choosing between the GPU probes needs timing and event-count smoke tests, and those make sense only after the archive reads.
- **Why no split:** one archive pass separates most of these hypotheses.
- **Priority:** stays high, because the byte audit can invalidate all downstream work.

```vote
next: S1
focus: [C-0037, C-0041, C-0036, C-0045, C-0043]
reason: "Run zero-GPU archive checks first: a byte audit of memory accounting (C-0037), the FP16-wrong share of exclusive wins (C-0041), json_kv's contribution at the target budgets (which decides whether the key-collision retrieval hypothesis C-0043 matters), stop-after-correct-prefix counts (C-0045), and the panel re-score (C-0036). These can eliminate several explanations for why no knapsack-free pool beats the knapsack before any GPU is spent."
est_cost_gpu_h: 0
unresolved_fatal: []
kill: []
park: []
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: high
escalate: false
escalate_reason: ""
```