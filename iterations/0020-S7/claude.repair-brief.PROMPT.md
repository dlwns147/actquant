# Format repair

Your previous answer to a task is in `previous_answer.md`. It is missing a valid machine-readable block fenced as `~~~brief`. Re-emit ONLY that block, consistent with the conclusions of your previous answer (do not change them). Required format:

~~~brief
**What changed.** One sentence: what we now know that we did not before (facts only, e.g. "E-0002 (width-2 ablation) ran: task-B loss 0.21 vs 0.83 at width 1").
**What was run.** The experiment in plain words, including the comparison it makes.
**Result.** The key numbers next to what the prereg predicted (with units, seeds, and the baseline).
**Checks.** Sanity / known-answer test outcome; any deviation from the prereg.
**Caveats.** Anything that could make the numbers misleading (bugs found, too few seeds, budget cut short).
~~~

## Run info
```yaml
iteration: 20
stage: S7
stage_name: execute
next_free_claim_id: C-0046
active_experiment: E-0004
focus: []
gpu_h_remaining: 1500
human_language: en
research_md_exists: true
thread:
  id: queue
  title: experiment queue (E-0004)
  scope: []
  parent: null
  priority: normal
other_threads:
- id: main
  title: main
  scope: []
  stage: S1
  status: active
  priority: high
- id: T01
  title: A per-pair constant class-preference offset accounts for the knapsack's TREC
    coarse gain over FP16 under each fixed label map.
  scope:
  - C-0024
  stage: S8
  status: active
  priority: low
- id: T02
  title: Compression allocation improves within-pair question ordering (class discrimination)
    on TREC coarse relative to FP16.
  scope:
  - C-0025
  stage: S8
  status: paused
  priority: low
- id: T03
  title: Repeated queries narrow archived intervals
  scope:
  - C-0031
  stage: S8
  status: active
  priority: low
- id: T04
  title: Calibration draw changes paired advantage
  scope:
  - C-0032
  stage: S8
  status: paused
  priority: low
- id: T05
  title: Search seeds select distinct near-ties
  scope:
  - C-0033
  stage: S8
  status: active
  priority: normal
- id: T06
  title: Key precision predicts retrieval loss
  scope:
  - C-0034
  stage: S8
  status: paused
  priority: low
- id: T07
  title: Small pool plus noise hides winners
  scope:
  - C-0038
  stage: S1
  status: active
  priority: normal
- id: T08
  title: Module precision thresholds cause benchmark damage
  scope:
  - C-0040
  stage: S1
  status: active
  priority: normal
- id: T09
  title: Compression corrects FP16 reference errors
  scope:
  - C-0041
  stage: S1
  status: active
  priority: normal
experiment_queue:
  queued: []
  running:
  - E-0002
  - E-0004
  - E-0003
  inbox: []
  mine_pending: []
  room: 24
experiment_dir: experiments/E-0004
job_command: /login2-data/leesangjun/SJ/actquant/rloop/.venv/bin/python -m rloop --root
  /login2-data/leesangjun/SJ/actquant/rloop job --exp E-0004 --
executor: 'SLURM: the job command submits with `sbatch --wait` and blocks until the
  job ends; pass `--gpus N` (before `--`) to request GPUs.'
repair_tag: brief
repair_for_phase: exec
```
