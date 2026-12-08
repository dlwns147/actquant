E-0009 (the fixed-memory precision redistribution experiment) is running, and no results are available yet. [OBS:PROMPT.md] It directly tests C-0040 (the hypothesis that crossing precision thresholds in a few modules causes benchmark damage) by asking whether a fitted cutoff predicts held-out calibration errors better than both mean precision and a linear effect in the same modules. [OBS:experiment/prereg.md] The cheapest next step is S8 because the running experiment already provides that comparison, and its precision will determine whether a follow-up can distinguish the explanations. [INFER]

```vote
next: S8
focus: [C-0040]
reason: "Use the running fixed-memory experiment to determine whether module cutoffs predict held-out wrong answers beyond a linear bit-width effect at each budget. If too few errors occur to distinguish the models, leave the threshold hypothesis unresolved."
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