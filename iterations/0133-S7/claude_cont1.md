Choosing the keys by their effect on the answer block still did not reach the required widening: the answer block's key range grew 1.139× on average, against the 2× the prereg asks for. The 2-bit-key allocation trailed the 4-bit-key one by 17–23 points in every layout, so the two never swapped order. All five sanity tests passed, the engine precheck passes, and `poc.md` is rebuilt; the full report is in `experiments/E-0028/exec_report.md`.

The first 10 matched items, checked before the other 90 were scored, gave 1.136×. The selector itself predicted about 1.148×, so the measured widening matches what the chosen keys could deliver.

Compute used is 7.91 of the 10 GPU-hours, so there is not enough left for another full rerun of this size under the cap.

```exec-report
status: done
gpu_h_used: 7.91
results_dir: experiments/E-0028/results
sanity_test_passed: true
infeasible: false
deviations: ["fix round 3: destination-aware donors — greedy per layer, each pick maximizing the marginal gain of the rotated answer-block max-minus-min range (summed over KV heads and channels) after replacing the next filler slot; candidates = non-sink quantized tokens outside the gold record and outside the answer block; frozen in results/rows_v3/donors.jsonl (selector-predicted ratio 1.148; mean 7.996 of 8 moved)", "exposure checked on items 0-9 matched across arms (key_lean 1.136) before items 10-99, in the same job", "native-layout rows reused from round 0 (code path unaffected by the selector)", "json_kv items re-implemented in HELMET's json_kv format with a fresh seed, disjoint from all HELMET json_kv UUIDs", "value bits fixed at 4 for both arms", "S bounds via max-|z| joint item bootstrap; metrics.json stores them as key_lean=[bound], key_rich=[0.0]", "reversal_S_upper95_if_exposed inapplicable (exposure < 2), stored as NaN", "poc.md and prediction figures rebuilt via rloop.viz.build", "no extension to 200 items (exposure condition failed)", "jobs.jsonl counts cancelled-while-pending jobs 1717622/1717623/1719712 (0.57 GPU-h) that never ran on a GPU"]
changed_files_outside_experiment: ["search/tests/rloop/e0028_swap.py (new)", "search/tests/rloop/e0028_check.py (new)", "search/tests/rloop/e0028_swap2.py (new)", "search/tests/rloop/e0028_expo10.py (new)", "search/tests/rloop/e0028_swap3.py (new)", "search/tests/rloop/e0028_swap4.py (new)"]
summary: "Destination-aware donors, 100 items: exposure ratio 1.139 (needed >2; first ten 1.136); exact match key_rich 97/97/97% vs key_lean 80/80/74% (native/apart/together); S=-17 points, simultaneous 95% lower bound -26.0; kill row inapplicable; FP16 99%; all sanity tests passed; precheck OK"
```

~~~brief
**What changed.** E-0028 (packing-swap reversal screen) was rerun with the keys to move chosen specifically to widen the answer block's key range. The best widening this achieved was 1.139 times, against a required 2 times. The 2-bit-key allocation stayed behind the 4-bit-key allocation in every layout.
**What was run.** The run used 100 new synthetic key-value lookup prompts of about 16,000 tokens on Qwen3-8B. It compared two allocations at the same memory of about 5.76 gibibytes:
- 4-bit keys;
- 2-bit keys with more 4-bit weight layers.

Both used 4-bit values. Each prompt was scored in three layouts: no swap (the baseline), extreme keys moved away from the answer's block, and extreme keys moved into it. In each layer, 8 tokens were picked one at a time. Each pick was the token that most widens the answer block's key range, in the quantizer's own rotated coordinates. The choice was made once from the unquantized model and reused for every allocation and layout. The widening was checked on the first 10 prompts before the other 90 were scored. There was one greedy run per prompt.
**Result.**
- Key-range widening: 1.139 times on average, between 1.119 and 1.161 per prompt. The prediction was above 2 times. The first 10 prompts gave 1.136, and the selection itself predicted about 1.148.
- Exact match, 4-bit keys: 97% in all three layouts.
- Exact match, 2-bit keys: 80% with no swap, 80% moved away, 74% moved in.
- Reversal score: −17 points, with a lower 95% bound of −26 points. The prediction was above +10.
- The "no material reversal" kill check is not applicable, because the widening stayed below 2 times.
- Unquantized model: 99% exact match.
**Checks.** All five sanity tests passed: a planted spike affected only its own block, shuffling within a block changed nothing, the probe matched the repository's cache exactly, the two allocations were 0.0047 gibibytes apart, and the unquantized model scored 99%. The analysis confirmed that the frozen choice was used and that the swap replaced exactly the intended filler slots. The engine's file check passes, and the summary page was rebuilt.
**Caveats.** There is one deterministic run per prompt. The results without a swap were reused from the first run. Graphics-processor use is 7.9 of the 10 hours allowed, including 0.57 hours logged for three jobs that were cancelled before they ran.
~~~