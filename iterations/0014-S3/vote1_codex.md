C-0039 (compression error along directions that distinguish answers) and C-0042 (answer stability when inputs are shuffled) can rank the same memory-matched configurations differently. A shared diagnostic using configurations where the rankings disagree would distinguish the two explanations. Neither has experimental support yet. [OBS:current/synthesis.md] [INFER]

First check C-0037 (reported versus recomputed memory) at both target budgets, then use a short GPU pilot to measure runtime and count ranking disagreements before committing to a larger comparison. [INFER]  
C-0038 (winner prevalence in a randomly sampled pool), C-0040 (module-specific precision thresholds), C-0041 (compression correcting errors of the 16-bit reference model), and C-0036 (task-panel weighting changing the baseline comparison) have independent tests and can proceed in parallel. [OBS:current/synthesis.md] [INFER]  
C-0043 (retrieval-key collisions) and C-0044 (obsolete retrieved values) share a crossed retrieval probe. Keep them together pending the archive check of how much retrieval contributes to the target-budget gap. [OBS:current/synthesis.md] [INFER]

```vote
next: S1
focus: [C-0037, C-0039, C-0042]
reason: "Recompute memory at 5.155 and 5.762 GiB, then measure how often an answer-direction error score and a shuffle-stability score prefer different configurations. That count determines whether a small paired test can distinguish the proposed search metrics."
est_cost_gpu_h: 2
unresolved_fatal: []
kill: []
park: []
kill_direction: false
exploration_exception: false
calibration_passed: null
split: [C-0038, C-0040, C-0041, C-0036]
priority: high
escalate: false
escalate_reason: ""
```