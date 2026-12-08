I vote for S3 (hypothesis development). The PI has authorized a prospective verdict on six tasks with verified fresh items and identified a gap in the research portfolio: all current threads study evaluation or mechanisms, while none develops a new search metric or method. [OBS:process/directives.md]

E-0007 (the locked audit of historical prompt exposure) can clarify whether PopQA questions were wrongly excluded, but its result is unnecessary for designing methods for the six authorized tasks. [OBS:experiment/prereg.md] [INFER]

C-0011 (whether an independently generated pool contains an allocation that beats both baselines) gives S3 a concrete test: distinguish failure to generate a competitive allocation from failure to select one. [OBS:knowledge/claims.jsonl] [INFER]

```vote
next: S3
focus: [C-0011]
reason: "Develop at least three independent search metrics or methods derived from how weight quantization, key/value cache quantization, and pruning affect scored decisions. Give each a falsifier and a minimal GPU test on fresh items, then split candidates needing different experiments into separate threads."
est_cost_gpu_h: 0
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