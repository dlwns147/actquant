# Fix round

Your run of this experiment came back with the problems below. Fix every blocking one with the smallest change, rerun only what it affects, keep the rules you were given, and end with the exec-report and brief blocks again. `audit_feedback.md` in the experiment directory has the same text.

# Blocking issues from the engine's pre-audit check (round 1)

- results/per_unit.jsonl is missing: the engine recomputes the verdict from it (one line per unit and arm: {"metric", "group", "unit", "value"})


## Run info
```yaml
iteration: 132
stage: S7
stage_name: execute
active_experiment: E-0041
gpu_h_remaining: 1443.41
human_language: en
experiment_dir: experiments/E-0041
job_command: /usr/bin/python3 -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop
  job --exp E-0041 --
precheck_command: /usr/bin/python3 -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop
  precheck --exp E-0041
executor: 'SLURM: the job command submits with `sbatch --wait` and blocks until the
  job ends; pass `--gpus N` (before `--`) to request GPUs.'
start_from: Use the feature encoding and memory calculation in tests/rloop/pooled_feasible_cover_replay.py
  as implementation references. Build a separate runner for incumbent and one-edit
  matching.
one_item_command: bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "cd /login2-data/leesangjun/SJ/actquant/search
  && python3 -B -u tests/rloop/cross_cap_repair_replay.py --archive qwen-genome --round
  1 --smoke"
expected_fields: Archive, round, adjacent caps, prior parent IDs and scores, eligible
  child counts, exact-byte match count, selected pair IDs, edited coordinate, feasibility
  checks, and record-improvement flags after reveal. A real round with zero matches
  should emit a valid zero count.
audit_feedback: experiments/E-0041/audit_feedback.md
```


---

**Before you finish:** your answer must contain a ````exec-report` block, a `~~~brief` block, exactly in the format given above.
