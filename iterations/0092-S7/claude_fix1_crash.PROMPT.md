# Fix round

Your run of this experiment came back with the problems below. Fix every blocking one with the smallest change, rerun only what it affects, keep the rules you were given, and end with the exec-report and brief blocks again. `audit_feedback.md` in the experiment directory has the same text.

# Run failure in round 0: crash

The run crashed. Fix the bug with the smallest change, rerun the sanity test, then rerun only what the bug affected. Do not change the method or the prereg.

Error: (see log)

Last lines of the failed job log:

```
RLOOP_PROVENANCE host=n86 cuda_visible=0 gpus=0, NVIDIA L40S
__RLOOP_T0 1796345837
SLURM_SUBMIT_DIR=/login2-data/leesangjun/SJ/actquant/rloop
[cpu_job] leesangjun_actquant_1716391_30564: pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/t14_redund.py --arm all --rung A --n 1 --smoke --check-inputs --plan-out /data-store1/leesangjun/SSD/SJ/actquant_rloop/T14/plan.json --out /data-store1/leesangjun/SSD/SJ/actquant_rloop/T14/smoke.jsonl
a827da4915560c4fc5598252febbb838f0570e6590fdd8ff4e341962b0f3b7fa
[stage] /local-data/leesangjun/leesangjun_actquant_1716391_30564 (synced to /home1 every 10 min and at exit)
DEPRECATION: Loading egg at /opt/conda/lib/python3.11/site-packages/hqq_aten-0.0.0-py3.11-linux-x86_64.egg is deprecated. pip 24.3 will enforce this behaviour change. A possible replacement is to use pip for package installation. Discussion can be found at https://github.com/pypa/pip/issues/12330
WARNING: Running pip as the 'root' user can result in broken permissions and conflicting behaviour with the system package manager, possibly rendering your system unusable.It is recommended to use a virtual environment instead: https://pip.pypa.io/warnings/venv. Use the --root-user-action option if you know what you are doing and want to suppress this warning.
usage: t14_redund.py [-h] --arm ARM --out OUT [--n N] [--smoke]
                     [--check-inputs]
t14_redund.py: error: unrecognized arguments: --rung A --plan-out /data-store1/leesangjun/SSD/SJ/actquant_rloop/T14/plan.json
script/cleanup.sh activated
[stage] moved to /home1 and removed /local-data/leesangjun/leesangjun_actquant_1716391_30564
leesangjun_actquant_1716391_30564
leesangjun_actquant_1716391_30564
Total reclaimed space: 0B
Total reclaimed space: 0B
__RLOOP_T1 1796346017
```


## Run info
```yaml
iteration: 92
stage: S7
stage_name: execute
active_experiment: E-0027
gpu_h_remaining: 1462.879
human_language: en
experiment_dir: experiments/E-0027
job_command: /usr/bin/python3 -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop
  job --exp E-0027 --
precheck_command: /usr/bin/python3 -m rloop --root /login2-data/leesangjun/SJ/actquant/rloop
  precheck --exp E-0027
executor: 'SLURM: the job command submits with `sbatch --wait` and blocks until the
  job ends; pass `--gpus N` (before `--`) to request GPUs.'
start_from: tests/rloop/t14_redund.py (UUID generator, three conditions, greedy decode
  of up to 48 tokens, teacher-forced gold-span log-probability, build_arm, run_arm).
  Change memory_of and build_arm to take (cap, low weight bits, high weight bits)
  from --rung. Add --plan-only, which writes plan.json and exits before any model
  load. Create the output directory unconditionally.
one_item_command: bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q
  --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl
  && python3 -u tests/rloop/t14_redund.py --arm all --rung A --n 1 --smoke --check-inputs
  --plan-out /data-store1/leesangjun/SSD/SJ/actquant_rloop/T14/plan.json --out /data-store1/leesangjun/SSD/SJ/actquant_rloop/T14/smoke.jsonl"
expected_fields: plan.json (written before any model load) holds, per rung and arm,
  the K/V bits, the raised-layer indices, arch_mem_bytes, GiB, slack to the cap and
  arch_hash. Each row holds arm, rung, cond, item_id, n_tok, slot_offsets, gold_lp_span,
  pred_text, exact, prefix_correct_chars, arch_mem_bytes, arch_hash, prompt_hash.
audit_feedback: experiments/E-0027/audit_feedback.md
```


---

**Before you finish:** your answer must contain a ````exec-report` block, a `~~~brief` block, exactly in the format given above.
