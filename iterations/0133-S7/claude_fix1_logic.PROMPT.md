# Fix round

Your run of this experiment came back with the problems below. Fix every blocking one with the smallest change, rerun only what it affects, keep the rules you were given, and end with the exec-report and brief blocks again. `audit_feedback.md` in the experiment directory has the same text.

# Blocking issues from audit round 0

- The selector at experiment/code/e0028_swap3.py:225–234 ranks the range lost from a donor's source block, while the decision uses range gained in the answer block after filler replacement. The measured 1.068-times exposure cannot establish the absence of material outliers, and destination-aware selection could change both the below-1.5-times refutation branch and eligibility for the 2-times reversal test. Freeze donors using the marginal change to the rotated answer-block extrema after each proposed swap and verify exposure on ten matched items before full scoring. [OBS:experiment/code/e0028_swap3.py:158] [OBS:experiment/code/e0028_swap3.py:225] [OBS:experiment/prereg.md:66] [INFER]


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
```


---

**Before you finish:** your answer must contain a ````exec-report` block, a `~~~brief` block, exactly in the format given above.
