I checked thread T02's state. This iteration's S1 synthesis created and locked a preregistration for E-0008. E-0008 is a diagnostic that scores all six TREC coarse labels for the 175 archived questions. It runs under 4 label maps on L40S GPUs and is capped at 10 GPU-hours. The guard for S7 (a locked prereg on the active experiment) is met, and no fatal flaw is still open. The obvious next step is to run it.

- E-0008 is the only planned experiment that separates C-0025 from its two rivals. C-0025 says the knapsack (budgeted compression allocation) improves within-pair question ordering on TREC coarse compared with FP16. C-0024 says the gain is a constant per-pair class-preference offset. C-0026 says the gain is a question-dependent shift that keeps the ordering. The run also produces the scores thread T01 needs, so it serves two threads. [OBS:experiment/prereg.md]
- It is cheap: an archive check first at 0 GPU-hours, then at most 10 L40S GPU-hours out of the 1500 GPU-hours left. A one-question smoke test, required by the directives, fixes the cost estimate. [OBS:experiment/prereg.md]
- Priority should stay low. The 12-03 PI directive ranks threads proposing a new search metric or method above diagnostic threads, and T02 is a diagnostic. Its result matters mainly as context for the main thread, telling it whether this TREC gain is something a fidelity-to-FP16 metric could ever reward. [OBS:process/directives.md]
- No split is needed, because C-0024, C-0025 and C-0026 are separated by this one experiment.

```vote
next: S7
focus: [C-0025]
reason: "Run E-0008, the locked six-class TREC coarse scoring diagnostic (175 archived questions x 4 label maps, at most 10 L40S GPU-hours). It is the one experiment that tells whether the knapsack's TREC coarse gain over FP16 (C-0025) comes from better class separation, from a constant label preference (C-0024), or from question-dependent shifts that keep the ordering (C-0026)."
est_cost_gpu_h: 10
unresolved_fatal: []
kill: []
park: []
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: low
escalate: false
escalate_reason: ""
```