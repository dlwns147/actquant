# Continue after the wait

Your previous call ended while your jobs were still running; the engine waited until they finished. Read their results (results/, results/jobs.jsonl, results/jobs/), finish the remaining steps without redoing finished ones, and end with the exec-report and brief blocks. If you start another long job, start it detached through the job command and report `status: running`.

## Run info
```yaml
iteration: 133
stage: S7
stage_name: execute
active_experiment: E-0028
gpu_h_remaining: 1443.035
human_language: en
experiment_dir: experiments/E-0028
job_command: /usr/bin/python3 -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop
  job --exp E-0028 --
precheck_command: /usr/bin/python3 -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop
  precheck --exp E-0028
executor: 'SLURM: the job command submits with `sbatch --wait` and blocks until the
  job ends; pass `--gpus N` (before `--`) to request GPUs.'
start_from: search/tests/rloop/t14_redund.py (it scores complete lookup answers with
  the cache populated and the last prompt token held back); add the key-slot swap
  before the quantizer and restore afterwards.
expected_fields: 'per item × allocation × layout: em, gen_tokens, gold_span_lp, first_wrong_token_logit_gap,
  exposure_ratio; per allocation: memory_gib, config hash'
audit_feedback: experiments/E-0028/audit_feedback.md
continue_after_wait: 'Your previous call ended while your jobs were still running.
  The engine waited until they finished. Continue from where you stopped: read their
  results in results/, finish the remaining steps, then report.'
```


---

**Before you finish:** your answer must contain a ````exec-report` block, a `~~~brief` block, exactly in the format given above.
