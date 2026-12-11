# Fix round

Your run of this experiment came back with the problems below. Fix every blocking one with the smallest change, rerun only what it affects, keep the rules you were given, and end with the exec-report and brief blocks again. `audit_feedback.md` in the experiment directory has the same text.

# Blocking issues from the engine's pre-audit check (round 1)

- exec-report does not say the sanity / known-answer test passed (sanity_test_passed: true)
- results/per_unit.jsonl is missing: the engine recomputes the verdict from it (one line per unit and arm: {"metric", "group", "unit", "value"})
- results/metrics.json is missing (needed for the preregistered predictions)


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
