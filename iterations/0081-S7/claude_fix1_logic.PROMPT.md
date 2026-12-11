# Fix round

Your run of this experiment came back with the problems below. Fix every blocking one with the smallest change, rerun only what it affects, keep the rules you were given, and end with the exec-report and brief blocks again. `audit_feedback.md` in the experiment directory has the same text.

# Blocking issues from audit round 0

- The selection-versus-held-out figure labels its selection-half bars as 95% intervals even though those same scores selected the allocations, and the interval calculation treats the choices as fixed. This can make the +4.00 percentage-point selection-half gap at 5.762 GiB look like evidence of a transferable advantage despite the negative held-out estimate. Remove the selection-half interval bars or label them explicitly as descriptive variability with no post-selection coverage claim. Keep the held-out interval and restrict the +2-point decision interpretation to the primary cap. [OBS:experiment/code/make_figures.py:9] [OBS:experiment/results/figures.yaml:3] [INFER]
- The held-out contrasts figure says a zero-crossing interval is unresolved at that cap. At 5.762 GiB, the task-specific-minus-common interval of −6.26 to +0.26 percentage points crosses zero and satisfies the preregistered KILL criterion because its upper bound is below +2 points. State that the zero line is a reference for the sign of a difference and annotate the primary +2-point criterion separately. This corrects the displayed conclusion without changing the estimates. [OBS:experiment/results/figures.yaml:9] [OBS:experiment/results/metrics.json] [OBS:experiment/prereg.md]


## Run info
```yaml
iteration: 81
stage: S7
stage_name: execute
active_experiment: E-0025
gpu_h_remaining: 1464.437
human_language: en
experiment_dir: experiments/E-0025
job_command: /usr/bin/python3 -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop
  job --exp E-0025 --
precheck_command: /usr/bin/python3 -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop
  precheck --exp E-0025
executor: 'SLURM: the job command submits with `sbatch --wait` and blocks until the
  job ends; pass `--gpus N` (before `--`) to request GPUs.'
one_item_command: bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "python3 -u tests/rloop/task_tradeoff_split.py
  --selftest --smoke-pair /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0023/results/runs/grid344/grid344.jsonl
  /login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0023/results/runs/knap7/knap7.jsonl
  --task json_kv --limit 1"
expected_fields: fixture_pass, task, cluster, input_sha256, both configuration names,
  original scores, paired difference in percentage points, generated-token counts
  and first-step top token IDs.
audit_feedback: experiments/E-0025/audit_feedback.md
```


---

**Before you finish:** your answer must contain a ````exec-report` block, a `~~~brief` block, exactly in the format given above.
