Voter 1's case is stronger, so I'm voting S5 (adversarial review). C-0039 is this thread's hypothesis: the knapsack allocation has more total error than s0le (the search-selected allocation) but less error along the directions that separate the leading token from its competitors. Every child hypothesis, C-0057 through C-0063, depends on E-0011. E-0011 is the full-sample prose test of that reversal, and it is still running with no audited result. E-0018 (matched competitor substitution) is already queued and depends on E-0011.

Voter 2 proposed S1, which would design another donor experiment to separate C-0058 (protection follows the leading token) from C-0059 (protection spans plausible tokens shared across leading tokens). That would be a third level of conditional experiments. We don't yet know whether the reversal exists, or whether E-0011 saves the aligned hidden states that any donor analysis needs.

S5 costs nothing and is where flaws are cheapest to kill:
- **Arbitrary choices:** C-0062 (outlier positions or channels drive the extra total error) uses an untuned "top 1% of positions / eight channels" trim. C-0060 (a mixture across confidence levels explains the pooled result) relies on a tolerance that has not been specified.
- **Unset margins:** the C-0058 and C-0059 falsifiers need "comparable rank, overlap and coverage" and an equivalence margin, and none of these is set yet.
- **Zero-cost checks:** look up the archived knapsack-vs-s0le ordering of top-two logit-gap error, and inspect E-0011's manifest to confirm it saves the aligned states.

If the states are missing, S1 work on donors would be wasted. Any changed-token donor design should come after S5 has fixed these margins.

```vote
next: S5
focus: [C-0039, C-0057, C-0058, C-0059, C-0060, C-0062]
reason: "While E-0011 (the full prose test of whether the knapsack has more total error but less error along leading-token-versus-competitor directions) is still running, stress-test the conditional child hypotheses at zero GPU cost: arbitrary outlier trims in C-0062, unset tolerances in C-0060 (confidence-strata mixture), and the missing rank/overlap/coverage and equivalence margins for C-0058 (leading-token protection) versus C-0059 (shared plausible-token protection). Also check that E-0011 saves the aligned hidden states every donor analysis needs, before designing another conditional experiment."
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