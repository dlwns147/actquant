# Continue this experiment

The engine restarted while you were working on this experiment and your session is resumed. Your files are in place and jobs you started may still be running or have finished (see results/jobs/ and results/jobs.jsonl). Continue from where you stopped; do not redo finished steps. Follow the same rules as before and end with the exec-report and brief blocks.

## Run info
```yaml
iteration: 137
stage: S7
stage_name: execute
active_experiment: E-0035
gpu_h_remaining: 1443.41
human_language: en
experiment_dir: experiments/E-0035
job_command: /usr/bin/python3 -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop
  job --exp E-0035 --
precheck_command: /usr/bin/python3 -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop
  precheck --exp E-0035
executor: 'SLURM: the job command submits with `sbatch --wait` and blocks until the
  job ends; pass `--gpus N` (before `--`) to request GPUs.'
start_from: Run the embedded smoke code, then reuse its pool, prompt and forward functions
  in a new tests/rloop/t19_gap.py. The existing tests/rloop/t14_redund.py shows the
  native inference pattern. Use empty evaluator loaders and offline checkpoint access.
  Generate both full query sets inside the run.
one_item_command: bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "set -o pipefail
  && pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl
  /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && grep -qx '# T19_SMOKE_BEGIN'
  /NAS/SJ/actquant/rloop/experiments/E-0035/prereg.md && sed -n '/^# T19_SMOKE_BEGIN$/,/^#
  T19_SMOKE_END$/p' /NAS/SJ/actquant/rloop/experiments/E-0035/prereg.md | python3
  -B -u -"
expected_fields: Frozen allocation hashes, accounted memory at both physical lengths,
  query ID, layout, token hash, first and last rotary indices, physical cache length,
  generated token IDs, parsed answer, exact match, first gold-token logit, load time
  and layout timings, and a zero-gap parity result.
```


---

**Before you finish:** your answer must contain a ````exec-report` block, a `~~~brief` block, exactly in the format given above.
