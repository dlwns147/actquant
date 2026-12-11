# Fix round

Your run of this experiment came back with the problems below. Fix every blocking one with the smallest change, rerun only what it affects, keep the rules you were given, and end with the exec-report and brief blocks again. `audit_feedback.md` in the experiment directory has the same text.

# Blocking issues from audit round 0

- The scored replay in tests/rloop/thinkq_noise_probe.py:98-119 uses unchanged values and 32-bit floating-point attention and projection. The parity branch at lines 174-195 applies the real cache's value rounding and uses the model kernel and projection for the reported pass. Even the partial 32-bit attention diagnostic exceeds the preregistered relative output-error limit of 0.001 in 140 of 144 full-run checks. Sanity check (b) determines whether either primary gain can enter the decision rule. Share the scoring implementation with parity, pass the one-document check, and recompute both held-out gains.


## Run info
```yaml
iteration: 107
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
```


---

**Before you finish:** your answer must contain a ````exec-report` block, a `~~~brief` block, exactly in the format given above.
