E-0027 finished with outcome I. The fp16 reference failed the pre-set accuracy gate, so the question has no answer and the main comparison was not computed. All five jobs ended with return code 0.

The fp16 model got 14, 16 and 12 of 30 pilot items exact in the S_early, S_late and R conditions, against a required 27 of 30. Over 400 items it got 0.350, 0.370 and 0.3075, against a required 0.90. Of the 1,200 fp16 rows, 779 were wrong only because the model gave a verbose answer with the UUID inside it, and the parser accepts only a UUID at the start. Only 10 rows were truly wrong, and the other 411 were exact.

The compressed arms also failed their band at both rungs, with 30-item single-copy accuracy of 0.0 for KVq_lean (K and V at 2 bits). W_lean (K and V at 4 bits) got 0.300 at rung A and 0.067 at rung B.

I did not extend the lean arms past 30 items, and I did not produce `metrics.json` or the figures. I didn't run the precheck because the contrast was never computed. Everything is in `experiments/E-0027/exec_report.md`, with the gate output in `results/logs/gate.json` and the failure breakdown in `results/logs/g0_diagnostic.txt`.

```exec-report
status: done
gpu_h_used: 6.0
results_dir: experiments/E-0027/results
sanity_test_passed: false
infeasible: false
deviations: ["Outcome I per decision rule: gate G0 failed (fp16 pilot 14/16/12 of 30) and G1/G2 failed (KVq_lean mean single-copy exact 0.0 at both rungs); lean arms not extended beyond 30 items; contrast, metrics.json and figures not produced", "Analysis self-test was run directly on the login node, not through the job command"]
changed_files_outside_experiment: ["search/tests/rloop/t14_redund.py", "search/tests/rloop/t14_analyze.py (new)"]
summary: "fp16 reference exact match 0.35/0.37/0.3075 over 400 items (needed 0.90), mostly due to verbose answers the strict parser rejects; no memory-matched pair passed the accuracy band, so outcome I and no contrast computed"
```

~~~brief
**What changed.** E-0027 (second-gold-copy test, cache-lean versus weight-lean at equal memory) ended with outcome I. The fp16 reference scored 0.35, 0.37 and 0.31 exact match over 400 items, against a required 0.90, so the setting cannot decide the question.
**What was run.** Qwen3-8B on 16K-token UUID key-value prompts in three conditions: gold early, gold late, and gold twice. The fp16 model ran on 400 items. The two compressed arms (weights at higher precision, KV cache at 2 bits, and the reverse) ran on 30 pilot items at two memory budgets.
**Result.** fp16 pilot exact match was 14, 16 and 12 of 30 (required at least 27). Over 400 items it was 0.350, 0.370 and 0.3075 (required 0.90). Of the 1,200 fp16 answers, 779 were rejected only because the UUID sat inside a verbose sentence. The cache-lean arm scored 0.0 at both budgets, and the weight-lean arm scored 0.300 and 0.067. No gap or interaction was computed. This was a single seed, greedy decoding, one fixed item set.
**Checks.** The memory plan check passed, and the repeated-item log-probability check was identical (difference 0.0). The fp16 accuracy check failed, and the pilot gates found no budget with both arms in the 0.15 to 0.85 band.
**Caveats.** The strict parser, which needs the UUID at the very start of the answer, appears to drive the fp16 failure. This is a count of rejected answers, not a causal test. The cache-lean arm at 0.0 means it cannot be compared at these budgets. The analysis self-test was run directly on the login node and not through the job command.
~~~