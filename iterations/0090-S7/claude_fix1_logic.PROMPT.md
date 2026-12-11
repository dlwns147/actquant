# Fix round

Your run of this experiment came back with the problems below. Fix every blocking one with the smallest change, rerun only what it affects, keep the rules you were given, and end with the exec-report and brief blocks again. `audit_feedback.md` in the experiment directory has the same text.

# Blocking issues from audit round 0

- The donor selector in experiment/code/e0028_swap.py:121–146 replaces the preregistered per-layer absolute key-range selection with per-head normalized deviation and restricts the candidate set. This can change the exposure ratio and both exact-match reversal gaps. Implement the preregistered selector, freeze donor positions across conditions, and verify exposure on the first ten items before scoring the full panel. [OBS:experiment/prereg.md] [OBS:experiment/code/e0028_swap.py] [INFER]
- The exporter in experiment/code/e0028_analyze.py:44–58 supplies a minus 7 percentage-point upper bound to the conditional kill row at 1.100 times exposure, so the engine returns kill despite the unmet 2-times precondition. Mark the row inapplicable until exposure reaches 2 times and label item-level exact-match outcomes separately from aggregate bounds. [OBS:experiment/results/metrics.json] [OBS:experiment/code/e0028_analyze.py] [OBS:/login2-data/leesangjun/SJ/actquant/rloop/rloop/viz.py] [INFER]
- The exact-match bar chart generated at experiment/code/e0028_analyze.py:66–71 starts at 60 percent and visually exaggerates the allocation gap. Regenerate it with a zero baseline or use a point plot. [OBS:experiment/results/figures/em_by_layout.png] [INFER]


## Run info
```yaml
iteration: 90
stage: S7
stage_name: execute
active_experiment: E-0028
gpu_h_remaining: 1444.126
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
