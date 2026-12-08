E-0028 (the packing-swap reversal screen) is still running. The full 100-item run is now submitted as jobs 1718408 (key_rich), 1718409 (key_lean) and 1718410 (FP16). No results are in yet.

**Smoke run (one item).** Both smoke jobs finished cleanly. On item e0028-0 the 2-bit-key arm (key_lean) gave the exact answer in all three layouts (no swap, apart, together), and so did the unquantized model. Every field the prereg asks for was produced, at about 5 s per layout.

**Sanity tests.**
- **Memory match (test 4):** passed.
- **Parity with the repository's own cache (test 3):** passed, maximum difference exactly 0.0.
- **Spike and no-op shuffle (tests 1 and 2):** these ran in the smoke job, but a bug in `e0028_swap.py` meant their results were never written. I fixed it. Each quantized job now reruns tests 1–3 on item 0 through a new check script, `e0028_check.py`, and the 100-item run only starts if they pass.

**Early exposure reading.** On the smoke item, moving the extreme keys into the answer's block raised the answer block's average key range only from 6.165 to 6.806. The prereg needs this to rise at least 2x for the test to count. This is one item only, so it is not a result yet.

**Other changes and notes.**
- I added the largest per-channel range of the answer block as a second exposure reading.
- `jobs.jsonl` records 0.19 GPU-hours each for the two first-round jobs I cancelled while they were still waiting in the queue (1717622/1717623), even though neither ran on a GPU.

```exec-report
status: running
gpu_h_used: 2.9
results_dir: experiments/E-0028/results
sanity_test_passed: false
infeasible: false
deviations: ["json_kv items re-implemented in HELMET's json_kv format (helmet.py has no generator); fresh seed, checked disjoint from all 360,000 HELMET json_kv UUIDs", "outlier selection per layer and per KV head, scored in the Hadamard-rotated basis the quantizer sees", "native (no-swap) layout run alongside apart/together as the prereg's baseline", "value bits fixed at 4 for both arms (K4V4 vs K2V4)", "sanity tests 1-2 results lost in the smoke run (recording bug, fixed); they are rerun as a gate inside each full-run job", "secondary exposure reading (top-channel block range) added", "jobs.jsonl lists cancelled-while-pending jobs 1717622/1717623 at 0.19 GPU-h each; they never ran on a GPU"]
changed_files_outside_experiment: ["search/tests/rloop/e0028_swap.py (new file)", "search/tests/rloop/e0028_check.py (new file)"]
summary: "Smoke runs passed (all fields present; parity diff 0.0; byte match 0.0047 GiB); sanity-gated full run of 100 items x 3 layouts x 2 arms plus fp16 submitted as jobs 1718408-1718410."
```

~~~brief
**What changed.** The one-item smoke runs of E-0028 (packing-swap reversal screen) worked end to end, and the full 100-item run is now queued.
**What was run.** The run compares two Qwen3-8B allocations at 5.762 gibibytes on one synthetic key-value lookup prompt of 16,156 tokens: 4-bit keys versus 2-bit keys with more 4-bit weight layers, both with 4-bit values. Each was scored with no swap, with extreme keys moved away from the answer's quantization block, and with them moved into it. The unquantized model was scored on the same prompt.
**Result.** On this single item the 2-bit-key allocation answered exactly in all three layouts, and so did the unquantized model. The answer block's average key range went from 6.165 to 6.806 when extreme keys were moved in; the prereg requires a rise of at least 2 times. One item only, not a result.
**Checks.** The memory match passed: 5.7613 versus 5.7567 gibibytes, 0.0047 apart, against a 0.02 limit. The match against the unmodified cache passed with a maximum difference of exactly 0. The block-location spike test and the no-change shuffle test ran, but their output was lost to a recording bug. The bug is fixed, and both tests now run as a gate at the start of each full-run job.
**Caveats.** The full run has not produced results yet. The usage log counts 0.19 graphics-processor-hours each for two jobs that were cancelled before they ever started on a GPU.
~~~