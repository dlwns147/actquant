E-0001 (the fresh-item and baseline-output audit) ended inconclusively. The archive lacks 200-item HELMET grid outputs at every budget, and three PopQA exclusions still need direct prompt evidence. [OBS:process/directives.md] [OBS:current/synthesis.md]  
I vote for S1 to distinguish C-0022 (genuine exhaustion of unused evaluation items) from C-0029 (items incorrectly marked as previously used). Tracing the three PopQA exclusions and checking exposure records task by task costs zero GPU-hours. Recovering one independent query would correct a zero count, but its sampling variance would still be unknown. [INFER]  
C-0031 (dependence among queries changes archived uncertainty intervals) can use archived paired scores. C-0033 (search-seed instability), C-0032 (calibration-dependent performance gaps), C-0034 (key-cache precision predicts retrieval loss), and C-0024 (a constant class-label preference explains classification gains) each need a different diagnostic and can proceed independently. [OBS:current/synthesis.md] [INFER]

```vote
next: S1
focus: [C-0022, C-0029]
reason: "Trace each disputed PopQA exclusion to a previously used prompt and verify the evidence behind each task reported to have zero unused queries. This directly tests whether any evaluation material was excluded in error without consuming fresh items or GPU time."
est_cost_gpu_h: 0
unresolved_fatal: []
kill: []
park: []
kill_direction: false
exploration_exception: false
calibration_passed: null
split: [C-0031, C-0033, C-0032, C-0034, C-0024]
priority: normal
escalate: true
escalate_reason: "Please clarify whether the six tasks with provisionally unused items may be reported as a separate diagnostic. The charter requires eight task families for a success claim, and the available archive cannot currently support that verdict."
```