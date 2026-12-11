# Fix round

Your run of this experiment came back with the problems below. Fix every blocking one with the smallest change, rerun only what it affects, keep the rules you were given, and end with the exec-report and brief blocks again. `audit_feedback.md` in the experiment directory has the same text.

# Blocking issues from the engine's pre-audit check (round 1)

- `overall_margin_met` has fewer units than the prereg's Size (520): allocation_cover: 1 - run the registered size or report the deviation
- `late_margin_met` has fewer units than the prereg's Size (520): allocation_cover: 1 - run the registered size or report the deviation
- `overall_no_advantage` has fewer units than the prereg's Size (520): allocation_cover: 1 - run the registered size or report the deviation


## Run info
```yaml
iteration: 105
stage: S7
stage_name: execute
active_experiment: E-0034
gpu_h_remaining: 1464.406
human_language: en
experiment_dir: experiments/E-0034
job_command: /usr/bin/python3 -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop
  job --exp E-0034 --
precheck_command: /usr/bin/python3 -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop
  precheck --exp E-0034
executor: 'SLURM: the job command submits with `sbatch --wait` and blocks until the
  job ends; pass `--gpus N` (before `--`) to request GPUs.'
start_from: Use tests/analysis/pick_convergence.py as the implementation reference
  for round boundaries and hard caps. Build tests/rloop/pooled_feasible_cover_replay.py
  and import compute_memory from utils.func.
expected_fields: Round index, cap in GiB, entering score, full-batch best score, policy,
  selected row IDs for deterministic policies, evaluation count, recovered gain and
  sanity status.
audit_feedback: experiments/E-0034/audit_feedback.md
```


---

**Before you finish:** your answer must contain a ````exec-report` block, a `~~~brief` block, exactly in the format given above.
