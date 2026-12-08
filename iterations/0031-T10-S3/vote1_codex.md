E-0011 (the full prose projection test) is still running. If it finds that knapsack preserves likely-token distinctions better than the search-selected allocation, E-0018 (matched competitor substitution) can test whether that advantage survives borrowing competitors from another prefix with the same leading token. [OBS:STATE.yaml] [OBS:experiment/prereg.md]

I vote for S1 to distinguish C-0058 (protection specific to a shared leading token) from C-0059 (protection shared across different leading tokens). E-0018 holds the leading token fixed, so both hypotheses can predict the same result. A comparison using the same recipient errors and donor sets with either matching or different leading tokens would separate their predictions, provided the saved states and donor coverage are adequate. [OBS:current/synthesis.md] [INFER]

```vote
next: S1
focus: [C-0058, C-0059]
reason: "Check whether aligned states and suitable donors exist, then preregister a comparison on the same prose prefixes. If the knapsack advantage survives borrowing token distinctions, test whether it persists when the donor’s leading token also changes, with donor rank, competitor overlap and recipient coverage matched."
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