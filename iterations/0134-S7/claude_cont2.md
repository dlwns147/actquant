The float16 reference now runs cleanly, but it fails the registered readability gate, so by the prereg's decision rule this experiment's outcome is HOLD. All three audit fixes are done and precheck reports OK.

**Gate result.** On the 32 pilot bundles, the float16 reference's long-arm score M (mean paired order score) is 0.984 (63 of 64 bundle–label-map pairs correct). That is above the 0.97 upper limit. The earlier bfloat16 reference had passed at 0.969 (62 of 64). All 1,024 float16 records have finite logits.

**Prediction rows.** The full run had already been carried out after the earlier bfloat16 gate passed. Under the prereg it would have stopped at HOLD before that run. Its numbers are reported for completeness, and no win or kill row passes:

| metric | predicted | observed |
|---|---|---|
| pooled_concordance_gain | > 0.05 | −0.0217 |
| pooled_lower95 | > 0 | −0.1522 |
| minimum_target_or_map_gain | > 0 | −0.0476 |
| bridge_gain | > 0 | −0.0145 |
| pooled_upper95 (kill) | < 0.05 | 0.1304 |
| bridge_upper95 (kill) | < 0 | 0.1014 |
| fp16_reversal_detected (kill) | > 0.5 | 0 |

All rows cover 25 configurations, 69 within-budget pairs, 128 bundles and seed 95. With the float16 reference, every compressed configuration scores below the reference on M.

**Checks and caveats.**
- Integrity checks on the production scoring path pass with zero mismatches, and the question-cluster bootstrap is in place.
- For float16 runs only, the new probe stores the 16-bit key/value cache unquantized, because the cache's 16-bit fake quantization overflows in float16.
- Recorded compute exceeds the 16 GPU-hour cap: 32.6 GPU-hours before these fix rounds, plus about 1.4 now.
- Questions shared between the LongBench and HELMET versions of TREC and TriviaQA are not linked in the bootstrap, because the two benchmarks use different key formats.

```exec-report
status: done
gpu_h_used: 1.4
results_dir: experiments/E-0032/results
sanity_test_passed: true
infeasible: false
deviations: [{what: "FP16 reference precision", registered: "fp16 reference", ran: "float16 reference on all 128 bundles; >=16-bit KV fake-quant is identity because 16-bit fake quant overflows float16; round-0 used bf16", affects_decision: false}, {what: "order of gate and full run", registered: "stop as HOLD if the reference long M is outside 0.55-0.97 on the 32-bundle pilot", ran: "full run executed after the round-0 bf16 gate passed (0.969); the registered float16 gate fails (0.984), so the registered outcome is HOLD and the full-run metrics are reported for completeness", affects_decision: false}, {what: "verdict-cluster bootstrap", registered: "joint resampling of underlying question clusters", ran: "Poisson(1) weight per cluster (E-0001 round1 map, 2,458 clusters) shared across arms/tasks/budgets; LongBench-HELMET cross-benchmark questions not linked", affects_decision: false}, {what: "GPU-hour cap", registered: "16 L40S GPU-h", ran: "about 34 GPU-h measured in jobs.jsonl", affects_decision: false}]
changed_files_outside_experiment: ["search/tests/rloop/t17_passage_order_v2.py (new)", "search/tests/rloop/t17_fp16_diag.py (new)", "search/tests/rloop/t17_fp16_diag2.py (new)"]
summary: "Float16 reference long-arm M on 32 pilot bundles is 0.984, above the 0.97 window, so the registered readability gate fails (HOLD); integrity checks and cluster bootstrap fixed; full-run metrics unchanged (gain -0.022, no win or kill row passes)."
```

~~~brief
**What changed.** The registered float16 reference now runs correctly, and it fails the readability gate. On the 32 pilot bundles its long-arm order score is 0.984, above the 0.97 upper limit, so the preregistered outcome is HOLD: the score lacks resolution on these prompts.
**What was run.** The full-precision reference model was scored in float16 on all 128 frozen document bundles, in four jobs. An earlier NaN problem was traced to the key/value cache's 16-bit fake quantization overflowing float16 and was fixed in the new probe only. The analysis now resamples underlying verdict questions jointly across tasks and budgets. The scoring code was checked end to end with constant, oracle and reversed-label inputs on every frozen prompt.
**Result.** The reference order score is 0.984 on the pilot bundles (bfloat16 earlier: 0.969) and 0.898 on all 128 bundles. The full-run metrics are unchanged, on 25 configurations, 69 pairs, 128 bundles and seed 95. The pooled concordance gain over measured J is −0.022, against a predicted gain above +0.05; its 95% bounds are −0.152 and 0.130. The bridge gain is −0.014, with an upper bound of 0.101. The float16 reversal check gives 0. No win or kill row passes.
**Checks.** The known-answer and answer-token checks pass on all 1,024 prompts. Rescoring the stored files found no mismatches. The engine precheck passes.
**Caveats.** The full run had already been done under the earlier bfloat16 gate; under the registered gate it would have stopped first. Recorded compute (about 34 GPU-hours) exceeds the 16 GPU-hour cap. Questions shared between the LongBench and HELMET versions of TREC and TriviaQA are not linked in the bootstrap.
~~~