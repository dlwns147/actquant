E-0011 (the full prose projection test) is running. E-0018 (the queued competitor-substitution test) holds the reference model’s leading token fixed, so even a clear advantage with borrowed competitors would leave open whether that advantage survives a change of leading token. [OBS:PROMPT.md] [OBS:experiment/prereg.md] [INFER]

I vote for S1 (diagnostic experiment design) because one paired comparison can distinguish C-0058 (protection follows the leading token) from C-0059 (protection extends across leading tokens). The cheapest first check is whether aligned hidden states and comparable donors exist for both conditions. [OBS:current/synthesis.md] [INFER]

```vote
next: S1
focus: [C-0058, C-0059]
reason: "Check whether saved states support both donor conditions on the same prose prefixes. If coverage permits, preregister how much the knapsack’s projected-error advantage over the search-selected allocation may change and still count as retained when the donor’s leading token changes. Match donor span rank and competitor overlap, and interpret the comparison only if the full prose test establishes the reversal at both memory budgets."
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