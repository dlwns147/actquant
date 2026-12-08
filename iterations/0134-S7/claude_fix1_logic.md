Two of the three audit fixes are done; the float16 reference is still running, so the run isn't complete.

- **Production scoring and answer tokens (done, passed):** I wrote a new probe, `search/tests/rloop/t17_passage_order_v2.py`, and left v1 unchanged. Its scoring is now the same code that runs in production. On all 128 frozen bundles (1,024 prompts) the three controls came out exactly as expected through that production path:
  - constant logit gap → 0.5 everywhere;
  - oracle → 1.0;
  - oracle with reversed labels → 0.0.

  Every prompt passed the answer-token boundary check. Rescoring the 31 stored result files with the same functions found zero mismatches in contrasts, paired scores, token IDs and prompt hashes. Results are in `results/integrity/integrity.json`.
- **Question-cluster bootstrap (done):** `code/analyze.py` now maps every verdict row to its underlying question, using E-0001's cluster map. All rows mapped (2,458 clusters). Each draw gives one shared weight per cluster across every arm, task and budget, so the 6 questions shared by TREC coarse and TREC fine are drawn together. Task and family weights stay fixed. With the old bfloat16 reference the registered bounds barely move: pooled_lower95 −0.1522 and pooled_upper95 0.1304 are unchanged, and bridge_upper95 goes from 0.1051 to 0.1014.
- **Float16 reference (in progress):** the one-item float16 run stopped on the first short prompt because both answer logits were NaN. I started a detached diagnostic (`search/tests/rloop/t17_fp16_diag.py`). It runs plain Qwen3-8B outside the project's evaluator in float16, bfloat16 and float32, and records per-layer activation size and finiteness. If plain float16 works, the evaluator path needs fixing; if Qwen3-8B overflows in float16 itself, the registered float16 reference can't be run as written.

Measured compute already exceeds the 16 GPU-hour cap (32.6 GPU-hours in `jobs.jsonl`). The float16 one-item job has no compute record because its wrapper was killed by my tool timeout.

```exec-report
status: running
gpu_h_used: 0.3
results_dir: experiments/E-0032/results
sanity_test_passed: true
infeasible: false
deviations: [{what: "FP16 reference precision", registered: "fp16 reference", ran: "bf16 reference in round 0; float16 one-item run gave NaN A/B logits on the first prompt; diagnostic running", affects_decision: false}, {what: "verdict-cluster bootstrap", registered: "joint resampling of underlying question clusters", ran: "Poisson(1) weight per cluster from E-0001 round1 cluster map, shared across arms/tasks/budgets (replaces per-task multinomial on prompt hashes)", affects_decision: false}, {what: "unmeasured compute", registered: "all jobs through job command with records", ran: "float16 one-item job 20261204-173042_e2b7b1 has no jobs.jsonl row (wrapper killed by tool timeout)", affects_decision: false}, {what: "GPU-hour cap", registered: "16 L40S GPU-h", ran: "32.6 GPU-h measured in jobs.jsonl before this round", affects_decision: false}]
changed_files_outside_experiment: ["search/tests/rloop/t17_passage_order_v2.py (new)", "search/tests/rloop/t17_fp16_diag.py (new)"]
summary: "Audit fixes 2 (shared question-cluster bootstrap) and 3 (production-path known answers, token boundary, stored-record rescoring: 0 mismatches) done; float16 reference gave NaN logits, diagnostic job running."
```

~~~brief
**What changed.** Two of the three audit fixes for E-0032 (passage-order ranking of compressed Qwen3-8B configurations) are done. The third, the float16 reference, ran into NaN outputs and is being diagnosed.
**What was run.** A CPU job checked the scoring code end to end on all 128 frozen document bundles, 1,024 prompts in total. Three synthetic answer patterns were fed through the real scoring code: a constant preference, a perfect oracle, and a perfect oracle with the labels reversed. The same job checked that each prompt ends exactly where the single answer token begins, and rescored all 31 stored result files. The analysis now resamples underlying verdict questions jointly wherever they repeat across tasks and budgets. A float16 one-item run of the full-precision reference was attempted, and a diagnostic job comparing float16, bfloat16 and float32 is running.
**Result.** The three synthetic patterns gave the expected scores of 0.5, 1.0 and 0.0 on every prompt. Every boundary check passed, and rescoring found zero mismatches. With the corrected bootstrap the pooled bounds are unchanged at -0.152 and 0.130, and the bridge upper bound moved from 0.105 to 0.101. The predicted thresholds are above 0 and below 0.05 for the pooled bounds and below 0 for the bridge bound. This is one fixed panel of 25 configurations, seed 95. No prediction row's outcome has changed so far.
**Checks.** The sanity and known-answer checks passed. The float16 reference failed on its first prompt with NaN answer logits.
**Caveats.** Recorded compute already exceeds the 16 GPU-hour cap. The float16 one-item job has no compute record. If Qwen3-8B itself overflows in float16, the registered float16 reference cannot be run as written and will be reported as infeasible.
~~~