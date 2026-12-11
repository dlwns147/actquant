# Fix round

Your run of this experiment came back with the problems below. Fix every blocking one with the smallest change, rerun only what it affects, keep the rules you were given, and end with the exec-report and brief blocks again. `audit_feedback.md` in the experiment directory has the same text.

# Blocking issues from audit round 0

- The splice parser counts repeated appearances of one key-value record as multiple source records at experiment/code/e0029_census.py:71 and :125. A token-verified 5.155 GiB draw in experiment/results/splice_rows.jsonl:1 is excluded even though its suffix appears in the same key-value record in the context and a demonstration. Deduplicate matches by record identity, add a repeated-record regression case, and recompute the verified splice count and eligible share.


## Run info
```yaml
iteration: 88
stage: S7
stage_name: execute
active_experiment: E-0029
gpu_h_remaining: 1464.406
human_language: en
experiment_dir: experiments/E-0029
job_command: /usr/bin/python3 -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop
  job --exp E-0029 --
precheck_command: /usr/bin/python3 -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop
  precheck --exp E-0029
executor: 'SLURM: the job command submits with `sbatch --wait` and blocks until the
  job ends; pass `--gpus N` (before `--`) to request GPUs.'
start_from: the existing E-0022 prompt-aligned recount script and e0013_score2.py
  for scorer replay, if present; otherwise new.
expected_fields: per json_kv failure target_marker_found, foreign_suffix_record_id
  or null, tokenization_verified; per cap hit boundary in {first newline, first sentence
  end, first 32 tokens}, correct_at_boundary, scorer_replay_matches, plus the scorer's
  monotonicity result
audit_feedback: experiments/E-0029/audit_feedback.md
```


---

**Before you finish:** your answer must contain a ````exec-report` block, a `~~~brief` block, exactly in the format given above.
