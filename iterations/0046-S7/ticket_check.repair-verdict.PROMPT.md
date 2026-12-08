# Format repair

Your previous answer to a task is in `previous_answer.md`. It is missing a valid machine-readable block fenced as ````verdict`. Re-emit ONLY that block, consistent with the conclusions of your previous answer (do not change them). Required format:

```verdict
run: true
reason: "one sentence a reader outside the project understands"
```

## Run info
```yaml
iteration: 46
stage: S7
process_mode: solo_with_gates
stage_name: execute
next_free_claim_id: C-0073
active_experiment: E-0013
focus: []
gpu_h_remaining: 1491.091
human_language: en
research_md_exists: true
thread:
  id: queue
  title: experiment queue (E-0013)
  scope: []
  parent: null
  priority: normal
other_threads:
- id: main
  title: main
  scope: []
  stage: S2
  status: active
  priority: normal
- id: T01
  title: A per-pair constant class-preference offset accounts for the knapsack's TREC
    coarse gain over FP16 under each fixed label map.
  scope:
  - C-0024
  stage: A
  status: active
  priority: low
- id: T02
  title: Compression allocation improves within-pair question ordering (class discrimination)
    on TREC coarse relative to FP16.
  scope:
  - C-0025
  stage: A
  status: paused
  priority: low
- id: T03
  title: Repeated queries narrow archived intervals
  scope:
  - C-0031
  stage: A
  status: active
  priority: low
- id: T04
  title: Calibration draw changes paired advantage
  scope:
  - C-0032
  stage: A
  status: paused
  priority: low
- id: T05
  title: Search seeds select distinct near-ties
  scope:
  - C-0033
  stage: A
  status: active
  priority: low
- id: T06
  title: Key precision predicts retrieval loss
  scope:
  - C-0034
  stage: A
  status: stopped
  priority: low
- id: T07
  title: Small pool plus noise hides winners
  scope:
  - C-0038
  stage: A
  status: active
  priority: high
- id: T08
  title: Module precision thresholds cause benchmark damage
  scope:
  - C-0040
  stage: A
  status: stopped
  priority: normal
- id: T09
  title: Compression corrects FP16 reference errors
  scope:
  - C-0041
  stage: A
  status: active
  priority: normal
- id: T10
  title: Error projected onto answer-discriminating directions
  scope:
  - C-0039
  stage: A
  status: active
  priority: normal
- id: T11
  title: Answer stability under shuffling explains wins
  scope:
  - C-0042
  stage: STOP
  status: done
  priority: low
experiment_queue:
  queued: []
  running:
  - E-0013
  - E-0019
  inbox: []
  mine_pending: []
  room: 3
targets: []
experiment_dir: experiments/E-0013
changed_targets: {}
requeued_after_interruption: true
thread_now:
  stage: A
  status: active
repair_tag: verdict
repair_for_phase: ticket_check
```
