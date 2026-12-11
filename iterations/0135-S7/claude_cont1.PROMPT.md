# Continue after the wait

Your previous call ended while your jobs were still running; the engine waited until they finished. Read their results (results/, results/jobs.jsonl, results/jobs/), finish the remaining steps without redoing finished ones, and end with the exec-report and brief blocks. If you start another long job, start it detached through the job command and report `status: running`.

## Run info
```yaml
iteration: 135
stage: S7
stage_name: execute
active_experiment: E-0036
gpu_h_remaining: 1443.41
human_language: en
experiment_dir: experiments/E-0036
job_command: /usr/bin/python3 -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop
  job --exp E-0036 --
precheck_command: /usr/bin/python3 -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop
  precheck --exp E-0036
executor: 'SLURM: the job command submits with `sbatch --wait` and blocks until the
  job ends; pass `--gpus N` (before `--`) to request GPUs.'
start_from: tests/rot_layer_probe.py; new file tests/rloop/thinkq_noise_probe.py.
  It replays KIVIFakeCache (old-key slice for moments, sink alignment, full-precision
  recent keys and values, per-query causal access).
one_item_command: bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q
  --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl
  && python3 -u tests/rloop/thinkq_noise_probe.py --n_doc 1 --layers 0 17 35 --parity
  --out save/rloop/T18_noise_onecheck.npz"
expected_fields: 'per (doc, layer, kbits ∈ {2,3,4,16}, p ∈ {0,16,32,48,64}, final_mask
  ∈ {on, off}): err, sig, bytes; plus sanity_fp_p0_err, parity_mask_match, parity_key_maxabs,
  parity_out_relerr at the first and final scored positions.'
audit_feedback: experiments/E-0036/audit_feedback.md
continue_after_wait: 'Your previous call ended while your jobs were still running.
  The engine waited until they finished. Continue from where you stopped: read their
  results in results/, finish the remaining steps, then report.'
```


---

**Before you finish:** your answer must contain a ````exec-report` block, a `~~~brief` block, exactly in the format given above.
