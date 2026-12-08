The synthesis was approved, and E-0002 (held-out class-offset test on 175 archived TREC coarse questions under four label maps) now has a locked preregistration, so the S7 guard is met. The experiment is cheap: 0 GPU-hours if the archived scores are complete, with a hard cap of 3 GPU-hours. It is also the most direct test of C-0024. The prereg measures three things that separate C-0024 from its competitors C-0025 (better ordering of questions from different classes) and C-0026 (a score shift that varies by question). They are the change in ordering, the accuracy gap left after applying offsets learned on other questions, and the share of the shift that varies by question.

Some uncertainties remain, but none is fatal. One is whether the archive covers enough scores. Another is whether 175 items give tight enough intervals for the ±0.02 margins. The third is the scale for kappa, the share of the score shift that varies by question. The prereg handles each one: missing coverage leads to an inconclusive result rather than a false verdict, and the prereg uses the squared scale while also reporting the RMS scale. The main limitation is that each arm has only one configuration, with no independent model seeds. That caveat belongs in the S8 analysis; it is not a reason to delay execution.

The result is shared with T02, which owns C-0025, so I give this thread high priority: a cheap run here could settle two threads at once.

```vote
next: S7
focus: [C-0024]
reason: "Run E-0002, the locked, cheap (0 to 3 GPU-hour) test of whether six class-preference offsets learned on some questions reproduce the knapsack's TREC coarse scores and accuracy on held-out questions, which separates C-0024 (constant class-preference offset) from the competing ordering-improvement and question-dependent-shift explanations."
est_cost_gpu_h: 3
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