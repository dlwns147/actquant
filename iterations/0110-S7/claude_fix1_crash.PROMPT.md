# Fix round

Your run of this experiment came back with the problems below. Fix every blocking one with the smallest change, rerun only what it affects, keep the rules you were given, and end with the exec-report and brief blocks again. `audit_feedback.md` in the experiment directory has the same text.

# Run failure in round 0: crash

The run crashed. Fix the bug with the smallest change, rerun the sanity test, then rerun only what the bug affected. Do not change the method or the prereg.

Error: (see log)

Last lines of the failed job log:

```
RLOOP_PROVENANCE host=n86 cuda_visible=0 gpus=0, NVIDIA L40S
__RLOOP_T0 1796359656
SLURM_SUBMIT_DIR=/login2-data/leesangjun/SJ/actquant/rloop
[cpu_job] leesangjun_actquant_1717920_15461: pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/t17_passage_order.py --one-item --arm s0le --budget 5.155 --seed 95
0ba650ce7b15e6e7af660a524a22f377e0cd0ec0cfe12e8559d69ca65ee2a46e
[stage] /local-data/leesangjun/leesangjun_actquant_1717920_15461 (synced to /home1 every 10 min and at exit)
DEPRECATION: Loading egg at /opt/conda/lib/python3.11/site-packages/hqq_aten-0.0.0-py3.11-linux-x86_64.egg is deprecated. pip 24.3 will enforce this behaviour change. A possible replacement is to use pip for package installation. Discussion can be found at https://github.com/pypa/pip/issues/12330
WARNING: Running pip as the 'root' user can result in broken permissions and conflicting behaviour with the system package manager, possibly rendering your system unusable.It is recommended to use a virtual environment instead: https://pip.pypa.io/warnings/venv. Use the --root-user-action option if you know what you are doing and want to suppress this warning.
python3: can't open file '/NAS/SJ/actquant/search/tests/rloop/t17_passage_order.py': [Errno 2] No such file or directory
script/cleanup.sh activated
[stage] moved to /home1 and removed /local-data/leesangjun/leesangjun_actquant_1717920_15461
leesangjun_actquant_1717920_15461
leesangjun_actquant_1717920_15461
Total reclaimed space: 0B
Total reclaimed space: 0B
__RLOOP_T1 1796359751
```


## Run info
```yaml
iteration: 110
stage: S7
stage_name: execute
active_experiment: E-0032
gpu_h_remaining: 1443.41
human_language: en
experiment_dir: experiments/E-0032
job_command: /usr/bin/python3 -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop
  job --exp E-0032 --
precheck_command: /usr/bin/python3 -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop
  precheck --exp E-0032
executor: 'SLURM: the job command submits with `sbatch --wait` and blocks until the
  job ends; pass `--gpus N` (before `--`) to request GPUs.'
start_from: tests/rloop/e0011_proj_v3.py for model construction and real prefill plus
  cached decode. Reuse the FP16 architecture branch and bypass default calibration-data
  initialization. Use tests/analysis/verdict_len.py and tests/analysis/panel_trust.py
  for stored verdict ingestion and weights. Implement tests/rloop/t17_passage_order.py
  as a new entry point.
one_item_command: bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q
  --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl
  && python3 -u tests/rloop/t17_passage_order.py --one-item --arm s0le --budget 5.155
  --seed 95"
expected_fields: document_hash, distractor_hashes, source_offsets, architecture_hash,
  cap_bytes, memory_bytes, label_map, presentation, prompt_hash, context_tokens, answer_token_ids,
  answer_logits, generated_token, signed_contrast, paired_score, elapsed_seconds,
  and peak_memory_bytes. One-item mode evaluates one real bundle at both lengths and
  both orders under both maps.
audit_feedback: experiments/E-0032/audit_feedback.md
```


---

**Before you finish:** your answer must contain a ````exec-report` block, a `~~~brief` block, exactly in the format given above.
