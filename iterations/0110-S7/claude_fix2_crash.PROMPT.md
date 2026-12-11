# Fix round

Your run of this experiment came back with the problems below. Fix every blocking one with the smallest change, rerun only what it affects, keep the rules you were given, and end with the exec-report and brief blocks again. `audit_feedback.md` in the experiment directory has the same text.

# Blocking issues from the engine's pre-audit check (round 1)

- `pooled_concordance_gain` has fewer units than the prereg's Size (128): passage_order: 1, measured_J: 1 - run the registered size or report the deviation
- `pooled_lower95` has fewer units than the prereg's Size (128): passage_order: 1, measured_J: 1 - run the registered size or report the deviation
- `minimum_target_or_map_gain` has fewer units than the prereg's Size (128): passage_order: 1, measured_J: 1 - run the registered size or report the deviation
- `bridge_gain` has fewer units than the prereg's Size (128): passage_order: 1, measured_J: 1 - run the registered size or report the deviation
- `pooled_upper95` has fewer units than the prereg's Size (128): passage_order: 1, measured_J: 1 - run the registered size or report the deviation
- `bridge_upper95` has fewer units than the prereg's Size (128): passage_order: 1, measured_J: 1 - run the registered size or report the deviation
- `fp16_reversal_detected` has fewer units than the prereg's Size (128): passage_order: 1 - run the registered size or report the deviation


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
