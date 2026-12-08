The one blocking issue is fixed, and the engine precheck now passes. I only reran the analysis script, so there was no GPU job and none of the observed numbers changed.

**The fix.** The precheck wanted per-unit values for `reversal_S_upper95_if_exposed` (the "no material reversal" kill row). Real numbers would have made the engine score it as a kill at 1.07× exposure, which audit issue 2 had already objected to. That row's entries in both `metrics.json` and `per_unit.jsonl` are now NaN, which the engine reads as "no data", so the row gives no verdict. Each `per_unit.jsonl` line carries a note saying the row is inapplicable because exposure is below 2×.

I updated the deviation entry in `exec_report.md` to match. The change itself is in `code/e0028_analyze.py`.

```exec-report
status: done
gpu_h_used: 5.26
results_dir: experiments/E-0028/results
sanity_test_passed: true
infeasible: false
deviations: ["fix round 1: donors selected per the prereg (per layer, shared across KV heads, max over heads/channels of absolute deviation from the per-channel median of FP16-model post-RoPE keys, all non-sink quantized tokens outside the gold record), frozen across arms and layouts via results/rows_v1/donors.jsonl; donors already in the destination block stay in place (mean 7.97 of 8 moved)", "exposure verified on items 0-9 (1.073) before items 10-99, in the same job", "native-layout rows reused from round 0 (code path unaffected by the selector)", "json_kv items re-implemented in HELMET's json_kv format with a fresh seed, disjoint from all HELMET json_kv UUIDs", "value bits fixed at 4 for both arms", "S bounds via max-|z| joint item bootstrap; metrics.json stores them as key_lean=[bound], key_rich=[0.0]", "reversal_S_upper95_if_exposed is inapplicable (exposure < 2, audit issue 2): stored as NaN (no data) in metrics.json and per_unit.jsonl, each per-unit line annotated; precheck now passes", "no extension to 200 items (exposure condition failed)", "jobs.jsonl counts cancelled-while-pending jobs 1717622/1717623 at 0.19 GPU-h each"]
changed_files_outside_experiment: ["search/tests/rloop/e0028_swap.py (new)", "search/tests/rloop/e0028_check.py (new)", "search/tests/rloop/e0028_swap2.py (new)", "search/tests/rloop/e0028_expo10.py (new)"]
summary: "Prereg donor selector, 100 items: exposure ratio 1.074 (needed >2); exact match key_rich 97/97/98% vs key_lean 80/82/81% (native/apart/together); S=-15 points, simultaneous 95% lower bound -23.1; kill row inapplicable (NaN); FP16 99%; sanity tests passed; precheck OK"
```

~~~brief
**What changed.** The engine's file check had flagged missing per-item values for the "no material reversal" kill row of E-0028 (packing-swap reversal screen). That is fixed and the check now passes. No experiment numbers changed.
**What was run.** Nothing new on the graphics processor; only the analysis script was rerun. The experiment itself compares two allocations at the same memory of about 5.76 gibibytes on 100 synthetic lookup prompts of about 16,000 tokens: 4-bit keys versus 2-bit keys with more 4-bit weight layers. Each was scored with no swap, with extreme keys moved away from the answer's block, and with them moved into it.
**Result.**
- Key-range widening from the swap: 1.074 times, against a required 2 times.
- Exact match, 4-bit keys: 97%, 97% and 98% (no swap, moved away, moved in).
- Exact match, 2-bit keys: 80%, 82% and 81%.
- Reversal score: −15 points, with a lower 95% bound of −23.1 points. The prediction was above +10.
- The kill row is marked not applicable, because the key range did not widen 2 times.
**Checks.** The engine's file check passes. The kill row is now stored as "no data" for every item, with a note, rather than as a bound that would have counted as a kill at 1.07 times widening. All five sanity tests from the previous run still stand.
**Caveats.** There is one deterministic run per prompt. Graphics-processor use is about 5.3 of the 10 hours allowed, including 0.37 hours logged for two cancelled jobs that never ran.
~~~