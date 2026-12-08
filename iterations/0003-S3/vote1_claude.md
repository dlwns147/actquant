The S3 synthesis gives several competing hypotheses. They don't all wait on the same evidence, so per the PI's 2026-12-03 directive, the separable ones should get their own threads. The main thread's most urgent question costs no GPU time: are the "zero fresh clusters" counts real (C-0022, genuine exhaustion), or do they come from wrongly inferred exposures (C-0029)? It also needs to know whether repeated-query dependence makes the archived intervals too narrow (C-0031). One S1 diagnostic covers all three: trace the three disputed PopQA exclusions, check direct exposure witnesses, and redo the interval resampling at the query-cluster level. That needs a new locked prereg, which S1 creates. S7 is not possible because E-0001 ended as outcome I (inconclusive) and its audit failed.

Four hypotheses need different, independent GPU experiments, so I split them into threads:
- **C-0033:** independent search seeds give near-ties with different verdicts.
- **C-0032:** the paired gap depends on calibration.
- **C-0034:** attention-key precision predicts retrieval loss.
- **C-0025:** a question-ordering gain, which competes with C-0024 and C-0026. One label-offset experiment can separate all three, so C-0025 carries that group.

These four are the only threads that can produce a new search metric or method, so the main thread should not block them. The section-7 verdict-design question (whether a six-task diagnostic is permitted) needs the PI.

```vote
next: S1
focus: [C-0022, C-0029, C-0031, C-0014]
reason: "Run a zero-GPU diagnostic: trace the disputed PopQA exclusions and other excluded clusters to tell real fresh-item exhaustion (C-0022) from wrongly inferred exposure (C-0029), and resample the archived knapsack-vs-pick intervals by query cluster (C-0031), so we know what the final verdict can resolve (C-0014)."
est_cost_gpu_h: 0
unresolved_fatal: ["No verdict design yet satisfies charter section 7 given zero fresh clusters in 11 required tasks and missing HELMET-200 grid outputs (C-0022, C-0014)"]
kill: []
park: []
kill_direction: false
exploration_exception: false
calibration_passed: null
split: [C-0033, C-0032, C-0034, C-0025]
priority: high
escalate: true
escalate_reason: "Charter section 7 needs your decision. Provisionally, eleven required tasks have no fresh items left. Should a separately reported six-task diagnostic be allowed after picks are locked, with success still requiring a full eight-family fresh evaluation? Without this, no prospective verdict can be run."
```