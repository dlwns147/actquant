The rerun of the swapped layouts with the preregistered donor choice finished. Moving extreme keys into the answer's block widened its key range only 1.074× on average; the prereg requires at least 2×. The 2-bit-key allocation trailed the 4-bit-key one by 15–17 exact-match points in every layout. All sanity tests passed.

One precheck message remains on purpose. The engine reports that `per_unit.jsonl` has no numeric values for the "no material reversal" kill row. That is because the audit asked for this row to be marked inapplicable while exposure is below 2×. The full report is in `experiments/E-0028/exec_report.md`.

```exec-report
status: done
gpu_h_used: 5.26
results_dir: experiments/E-0028/results
sanity_test_passed: true
infeasible: false
deviations: ["fix round 1: donors selected per the prereg (per layer, shared across KV heads, max over heads/channels of absolute deviation from the per-channel median of FP16-model post-RoPE keys, all non-sink quantized tokens outside the gold record), frozen across arms and layouts via results/rows_v1/donors.jsonl; donors already in the destination block stay in place (mean 7.97 of 8 moved)", "exposure verified on items 0-9 (1.073) before items 10-99, in the same job", "native-layout rows reused from round 0 (code path unaffected by the selector)", "json_kv items re-implemented in HELMET's json_kv format with a fresh seed, disjoint from all HELMET json_kv UUIDs", "value bits fixed at 4 for both arms", "S bounds via max-|z| joint item bootstrap; metrics.json stores them as key_lean=[bound], key_rich=[0.0]", "reversal_S_upper95_if_exposed marked inapplicable (exposure < 2) per audit issue 2; the engine precheck therefore reports missing numeric per_unit values for that row", "no extension to 200 items (exposure condition failed)", "jobs.jsonl counts cancelled-while-pending jobs 1717622/1717623 at 0.19 GPU-h each"]
changed_files_outside_experiment: ["search/tests/rloop/e0028_swap.py (new)", "search/tests/rloop/e0028_check.py (new)", "search/tests/rloop/e0028_swap2.py (new)", "search/tests/rloop/e0028_expo10.py (new)"]
summary: "Prereg donor selector, 100 items: exposure ratio 1.074 (needed >2; first ten 1.073); exact match key_rich 97/97/98% vs key_lean 80/82/81% (native/apart/together); S=-15 points, simultaneous 95% lower bound -23.1; kill row inapplicable; FP16 99%; all sanity tests passed"
```

~~~brief
**What changed.** E-0028 (packing-swap reversal screen) has now been rerun with the token choice the preregistration specifies. Moving extreme keys into the answer's quantization block widened that block's key range only 1.074 times; the preregistration requires 2 times. The 2-bit-key allocation stayed 15 to 17 exact-match points behind the 4-bit-key allocation in every layout.
**What was run.** The run used 100 new synthetic key-value lookup prompts of about 16,000 tokens on Qwen3-8B. It compared two allocations at the same memory of about 5.76 gibibytes:
- 4-bit keys with 4-bit values;
- 2-bit keys with 4-bit values and more 4-bit weight layers.

Each prompt was scored in three layouts: no swap (the baseline), extreme keys moved away from the answer's block, and extreme keys moved into it. In each layer, the 8 tokens whose unquantized-model keys stretch a key range the most were chosen once. Both allocations and both layouts reused that same choice. The key-range widening was checked on the first 10 prompts before the other 90 were scored. Decoding was greedy, with one deterministic run per prompt.
**Result.**
- Key-range widening: 1.074 times on average, between 1.053 and 1.091 per prompt. The prediction was more than 2 times. The first 10 prompts gave 1.073.
- Exact match, 4-bit keys: 97% with no swap, 97% moved away, 98% moved in.
- Exact match, 2-bit keys: 80%, 82% and 81%.
- Reversal score: −15 points. Its lower 95% bound is −23.1 points; the prediction was above +10.
- The "no material reversal" kill check is marked not applicable, because the key range did not widen 2 times.
- Unquantized model: 99% exact match.
**Checks.** All five sanity tests passed again:
- a planted spike changed only its own 128-token block;
- shuffling within a block changed nothing;
- the unswapped probe matched the repository's own cache exactly;
- the two allocations differ by 0.0047 gibibytes, against a 0.02 limit;
- the unquantized model reached 99%, above the 90% minimum.

Deviations: the no-swap results were reused from the first run, since the token choice does not affect them, and both allocations used 4-bit values.
**Caveats.** There is one deterministic run per prompt. The engine's file check flags the not-applicable kill check as missing per-prompt values; this was done on purpose, as the audit asked. Graphics-processor use so far is about 5.3 hours of the 10 allowed, including 0.37 hours logged for two jobs that were cancelled before they ran.
~~~