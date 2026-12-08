The prereg for E-0009 is locked and the experiment is running. It is this thread's only pending experiment. E-0009 moves a fixed inventory of bits among modules to test whether frozen module-precision thresholds predict fresh decision errors better than a smooth precision model.

- Thread T08 (scope C-0040, the claim that crossing precision thresholds in a few modules causes benchmark damage) has no new evidence yet. It is still "hypothesized".
- The obvious next design work would be more knee or sweep probes. That would mostly guess at what E-0009 will measure directly, so it adds little information until the results arrive.
- The PI's directives of 2026-12-03 rank diagnostic threads below threads that build new search metrics or methods. This thread is a mechanism diagnostic, so it should not take scarce slots.
- The S8 guard (results in this thread's inbox, or this thread's experiments queued or running) is satisfied because E-0009 is in `mine_pending`.
- No fatal flaws are open and there is nothing to kill or split: the thread has a single hypothesis, and E-0009 tests it on its own.

```vote
next: S8
focus: [C-0040]
reason: "Wait for E-0009 (relocating a fixed bit inventory across modules to test whether frozen module-precision thresholds predict fresh decision errors better than a smooth precision model) and analyze it; designing more probes for C-0040 (module precision thresholds cause benchmark damage) before that result would mostly duplicate it."
est_cost_gpu_h: 0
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