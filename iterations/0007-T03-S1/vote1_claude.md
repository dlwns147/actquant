Prereg for E-0004 (a CPU-only replay that resamples repeated questions together) is now locked, and the experiment has no results yet. Calibration has passed. The S7 guard (a locked prereg on the active experiment) is met. The test costs 0 GPU-hours and only a few CPU-hours. Its result directly decides C-0031, which says repeated questions make the archived 5.155 GiB interval too narrow. Neither model flagged a fatal flaw. Optional extras, such as repeating the A100 run, stay outside the prereg. If C-0031 is supported, the main thread's historical verdict changes. So the priority is normal-to-high, but it uses no GPU and so contends for no GPU slots. I keep it at normal.

```vote
next: S7
focus: [C-0031]
reason: "Run the locked E-0004 replay (zero GPU-hours, a few CPU-hours): resample the stored knapsack vs prose-fidelity (s0le) paired scores with every repeat of a question drawn together, to test C-0031 (repeated questions made the archived 5.155 GiB interval of +0.11 to +1.60 macro points too narrow)."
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