# Fix round

Your run of this experiment came back with the problems below. Fix every blocking one with the smallest change, rerun only what it affects, keep the rules you were given, and end with the exec-report and brief blocks again. `audit_feedback.md` in the experiment directory has the same text.

# Blocking issues from audit round 1

- The donor selector in experiment/code/e0028_swap2.py:215–218 ranks unrotated distance from a global channel median, while the quantizer and the exposure calculation use rotated within-block maximum-minus-minimum ranges. The mismatch can change the exposure ratio and the claim disposition under the 1.5-times and 2-times thresholds. Freeze donors using a deterministic channel-range contribution rule in the quantizer's basis and verify the exposure on ten matched items. [OBS:experiment/code/e0028_swap2.py] [OBS:experiment/prereg.md] [INFER]
- The experiment summary at experiment/poc.md:23–33 and the prediction figure at experiment/figures/prediction-3.svg:12–17 still show the old minus 7 percentage-point bound and mark the conditional kill as met. The current machine-readable row is inapplicable. Refresh both outputs from the current results so a reader sees the hold outcome. [OBS:experiment/poc.md] [OBS:experiment/figures/prediction-3.svg] [OBS:experiment/results/metrics.json]


## Run info
```yaml
iteration: 109
stage: S7
stage_name: execute
active_experiment: E-0028
gpu_h_remaining: 1443.41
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
