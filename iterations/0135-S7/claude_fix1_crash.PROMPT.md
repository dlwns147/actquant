# Fix round

Your run of this experiment came back with the problems below. Fix every blocking one with the smallest change, rerun only what it affects, keep the rules you were given, and end with the exec-report and brief blocks again. `audit_feedback.md` in the experiment directory has the same text.

# Run failure in round 0: crash

The run crashed. Fix the bug with the smallest change, rerun the sanity test, then rerun only what the bug affected. Do not change the method or the prereg.

Error: (see log)

Last lines of the failed job log:

```
RLOOP_PROVENANCE host=n86 cuda_visible=0 gpus=0, NVIDIA L40S
__RLOOP_T0 1796359957
SLURM_SUBMIT_DIR=/login2-data/leesangjun/SJ/actquant/rloop
[cpu_job] leesangjun_actquant_1717990_28054: pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/thinkq_noise_probe.py --n_doc 1 --layers 0 17 35 --parity --out save/rloop/T18_noise_onecheck.npz
f33962fa5d164840dcc22a998d5c8bfab736e4835327f9a6344d03a9bcdd15b1
[stage] /local-data/leesangjun/leesangjun_actquant_1717990_28054 (synced to /home1 every 10 min and at exit)
DEPRECATION: Loading egg at /opt/conda/lib/python3.11/site-packages/hqq_aten-0.0.0-py3.11-linux-x86_64.egg is deprecated. pip 24.3 will enforce this behaviour change. A possible replacement is to use pip for package installation. Discussion can be found at https://github.com/pypa/pip/issues/12330
WARNING: Running pip as the 'root' user can result in broken permissions and conflicting behaviour with the system package manager, possibly rendering your system unusable.It is recommended to use a virtual environment instead: https://pip.pypa.io/warnings/venv. Use the --root-user-action option if you know what you are doing and want to suppress this warning.
python3: can't open file '/NAS/SJ/actquant/search/tests/rloop/thinkq_noise_probe.py': [Errno 2] No such file or directory
script/cleanup.sh activated
[stage] moved to /home1 and removed /local-data/leesangjun/leesangjun_actquant_1717990_28054
leesangjun_actquant_1717990_28054
leesangjun_actquant_1717990_28054
Total reclaimed space: 0B
Total reclaimed space: 0B
__RLOOP_T1 1796360046
```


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
```


---

**Before you finish:** your answer must contain a ````exec-report` block, a `~~~brief` block, exactly in the format given above.
