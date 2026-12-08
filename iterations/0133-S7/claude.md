The corrected donor selection made no difference to the outcome. Moving extreme keys into the answer's block widened its key range only 1.068× on average, against the 2× the prereg requires. The 2-bit-key allocation stayed 16–21 points behind the 4-bit-key one in every layout. The fix-round-2 job (1719771) finished cleanly, all sanity tests passed again, and the engine precheck passes. I rebuilt `poc.md` and the prediction figures from these results, so the kill row now shows "no data". The full report is in `experiments/E-0028/exec_report.md`.

```exec-report
status: done
gpu_h_used: 7.03
results_dir: experiments/E-0028/results
sanity_test_passed: true
infeasible: false
deviations: ["fix round 2: donor score = per-token contribution to its own 128-token block's max-minus-min key range in the quantizer's Hadamard-rotated basis, summed over KV heads and channels, on FP16-model post-RoPE keys; top 8 per layer by stable sort, shared across heads, frozen in results/rows_v2/donors.jsonl (mean 7.95 of 8 moved)", "exposure checked on items 0-9 matched across arms (key_lean 1.066) before items 10-99, in the same job", "native-layout rows reused from round 0 (code path unaffected by the selector)", "json_kv items re-implemented in HELMET's json_kv format with a fresh seed, disjoint from all HELMET json_kv UUIDs", "value bits fixed at 4 for both arms", "S bounds via max-|z| joint item bootstrap; metrics.json stores them as key_lean=[bound], key_rich=[0.0]", "reversal_S_upper95_if_exposed inapplicable (exposure < 2), stored as NaN", "poc.md and figures/prediction-*.svg rebuilt from current results via rloop.viz.build", "no extension to 200 items (exposure condition failed)", "jobs.jsonl counts cancelled-while-pending jobs 1717622/1717623/1719712 (0.57 GPU-h total) that never ran on a GPU"]
changed_files_outside_experiment: ["search/tests/rloop/e0028_swap.py (new)", "search/tests/rloop/e0028_check.py (new)", "search/tests/rloop/e0028_swap2.py (new)", "search/tests/rloop/e0028_expo10.py (new)", "search/tests/rloop/e0028_swap3.py (new)"]
summary: "Rotated-basis range-contribution donors, 100 items: exposure ratio 1.068 (needed >2; first ten 1.066); exact match key_rich 97/97/97% vs key_lean 80/81/76% (native/apart/together); S=-16 points, simultaneous 95% lower bound -25.0; kill row inapplicable; FP16 99%; all sanity tests passed; precheck OK"
```

~~~brief
**What changed.** E-0028 (packing-swap reversal screen) was rerun with the keys to move chosen in the same rotated coordinates and 128-token blocks the key quantizer uses. Even so, moving them into the answer's block widened its key range only 1.068 times, against a required 2 times. The 2-bit-key allocation stayed behind the 4-bit-key allocation in every layout.
**What was run.**
- Prompts: 100 new synthetic key-value lookup prompts of about 16,000 tokens, on Qwen3-8B.
- Allocations compared: 4-bit keys versus 2-bit keys with more 4-bit weight layers, both at about 5.76 gibibytes and both with 4-bit values.
- Layouts: no swap (the baseline), extreme keys moved away from the answer's block, and extreme keys moved into it.
- Key choice: in each layer, the 8 tokens that most widen their own block's key range were chosen once from the unquantized model and reused for every allocation and layout.
- Order: the widening was checked on the first 10 prompts before the other 90 were scored. Decoding was greedy, one run per prompt.
**Result.**
- Key-range widening: 1.068 times on average, between 1.049 and 1.083 per prompt. The prediction was above 2 times. The first 10 prompts gave 1.066.
- Exact match, 4-bit keys: 97% in all three layouts.
- Exact match, 2-bit keys: 80% with no swap, 81% moved away, 76% moved in.
- Reversal score: −16 points, with a lower 95% bound of −25 points. The prediction was above +10.
- The "no material reversal" kill check is not applicable, because the widening stayed below 2 times. The summary page and its prediction figures were rebuilt and now show this.
- Unquantized model: 99% exact match.
**Checks.**
- Sanity tests: all five passed again. A planted spike affected only its own block, shuffling within a block changed nothing, the probe matched the repository's own cache exactly, the two allocations were within 0.0047 gibibytes of each other, and the unquantized model scored above 90%.
- The engine's file check passes.
- The results without a swap were reused from the first run, since the key choice does not affect them.
**Caveats.** There is one deterministic run per prompt. Graphics-processor use is 7.0 of the 10 hours allowed; 0.57 of those hours were logged for three jobs that were cancelled before they ran.
~~~