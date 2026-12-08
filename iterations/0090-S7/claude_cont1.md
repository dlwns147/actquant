E-0028 (the packing-swap reversal screen) finished. All five sanity tests passed. The swap was supposed to put extreme keys into the answer's quantization block and widen its key range at least 2 times, but it only widened it about 1.10 times. The 2-bit-key allocation trailed the 4-bit-key one by 15–17 points in every layout. The engine's precheck passed. The full report is in `experiments/E-0028/exec_report.md`, with numbers in `results/summary.json` and figures in `results/figures/`.

```exec-report
status: done
gpu_h_used: 4.22
results_dir: experiments/E-0028/results
sanity_test_passed: true
infeasible: false
deviations: ["json_kv items re-implemented in HELMET's json_kv format (helmet.py has no generator); fresh seed, checked disjoint from all 360,000 HELMET json_kv UUIDs", "outlier selection per layer and per KV head, scored in the Hadamard-rotated basis the quantizer sees", "native (no-swap) layout run alongside apart/together as the prereg's baseline", "value bits fixed at 4 for both arms (K4V4 vs K2V4)", "sanity tests 1-2 lost in the smoke run (recording bug, fixed) and rerun as a gate inside each full-run job, where they passed", "secondary exposure reading (top-channel block range) added", "simultaneous bounds computed as a max-|z| joint item-bootstrap band (B=20000)", "metrics.json stores the S bounds as key_lean=[bound], key_rich=[0.0]; per_unit.jsonl S rows hold per-item apart-layout exact match (the binding side of S)", "no extension to 200 items (exposure condition failed)", "jobs.jsonl counts cancelled-while-pending jobs 1717622/1717623 at 0.19 GPU-h each; they never ran on a GPU"]
changed_files_outside_experiment: ["search/tests/rloop/e0028_swap.py (new file)", "search/tests/rloop/e0028_check.py (new file)"]
summary: "100 items: exposure ratio 1.100 (needed >2); exact match key_rich 97/97/98% vs key_lean 80/81/83% (native/apart/together); S=-16 points, simultaneous 95% [-25,-7]; FP16 99%; all sanity tests passed"
```

~~~brief
**What changed.** E-0028 (packing-swap reversal screen) finished on 100 items. Moving extreme keys into the answer's quantization block widened that block's key range only 1.10 times. The 2-bit-key allocation trailed the 4-bit-key allocation by 15 to 17 exact-match points in every layout.
**What was run.** The run used Qwen3-8B on 100 new synthetic key-value lookup prompts of about 16,000 tokens each. It compared two allocations at the same memory (5.76 gibibytes): 4-bit keys versus 2-bit keys with more 4-bit weight layers, both with 4-bit values. Each prompt was scored in three key layouts:
- no swap, the baseline;
- extreme keys moved away from the answer's block;
- extreme keys moved into the answer's block.

The unquantized model was scored once per prompt for reference. Decoding was greedy, with one deterministic run per item.
**Result.**
- **Key-range widening (exposure):** 1.100 times. The prediction was more than 2 times. Every item fell between 1.089 and 1.116.
- **Exact match, 4-bit keys:** 97% with no swap, 97% apart, 98% together.
- **Exact match, 2-bit keys:** 80% with no swap, 81% apart, 83% together.
- **Reversal score:** −16 points, with a simultaneous 95% interval of −25 to −7. The prediction was a lower bound above 10 points. The kill row's upper bound (−7) is below 10, but that row only applies once the 2 times widening is reached, and it was not.
- **Unquantized model:** 99% exact match.
**Checks.** All five sanity tests passed:
- A planted key spike changed only its own 128-token block, and nothing inside the unquantized first 128 tokens.
- Shuffling tokens within a block changed nothing (difference exactly 0).
- The unswapped layout matched the repository's own cache exactly (difference 0).
- The memory difference was 0.0047 gibibytes, against a 0.02 limit.
- The unquantized model reached 99% exact match, above the 90% minimum.

Main deviations: outlier keys were picked per layer and attention head in the rotated key basis, an extra no-swap layout was run as the baseline, and both arms used 4-bit values.
**Caveats.** There is one deterministic run per item. The reversal bounds are recorded in the metrics file as a value against a placeholder zero, so the engine's difference check reproduces them. The usage log counts 0.37 graphics-processor-hours for two jobs that were cancelled before they ran. Measured use is about 4.2 graphics-processor-hours of the 10 allowed.
~~~