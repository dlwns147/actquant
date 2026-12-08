E-0028 (the packing-swap reversal screen) is not done yet. The probe is written and the memory check passed, but the two one-item smoke runs are still waiting in the Slurm queue. No real items have been scored, and the full 100-item run has not started.

- **Probe:** `search/tests/rloop/e0028_swap.py` (copy in `experiments/E-0028/code/`). The repository's default cache path quantizes keys in 128-token blocks. The probe hooks that step, swaps 8 high-range key slots into or away from the gold answer's block, quantizes, then puts the keys back in their original positions before attention. The prompt and the values never change.
- **Memory check (sanity test 4) passed:** the 4-bit-key arm (key_rich) is 5.7613 GiB and the 2-bit-key arm (key_lean) is 5.7567 GiB. That is 0.0047 GiB apart, both under the 5.762 GiB cap.
- **Queued:** a key_lean run on one item in all three layouts, which also runs sanity tests 1–3, and an unquantized (FP16) run on one item. They are jobs 1717649 and 1717650.
- **Job mix-up:** my first submission of these two jobs lost its tracking when my 10-minute wait timed out. I cancelled those two pending jobs (1717622/1717623, never started) and resubmitted them detached.

When the engine calls back, I'll check the smoke outputs and sanity tests, then start the full run.

```exec-report
status: running
gpu_h_used: 0.0
results_dir: experiments/E-0028/results
sanity_test_passed: false
infeasible: false
deviations: ["json_kv items re-implemented in HELMET's json_kv format (helmet.py has no generator); fresh seed, checked disjoint from all HELMET json_kv UUIDs", "outlier selection per layer and per KV head, scored in the Hadamard-rotated basis the quantizer sees", "native (no-swap) layout run alongside apart/together as the prereg's baseline", "value bits fixed at 4 for both arms (K4V4 vs K2V4)", "first smoke submission (1717622/1717623) cancelled while pending after its wrappers were killed by a tool timeout; resubmitted as 1717649/1717650"]
changed_files_outside_experiment: ["search/tests/rloop/e0028_swap.py (new file)"]
summary: "Probe written; byte match passed (5.7613 vs 5.7567 GiB, cap 5.762); one-item smoke and sanity jobs (key_lean, fp16) queued on Slurm; full run not started."
```

~~~brief
**What changed.** The E-0028 probe (packing-swap reversal screen) is built, and the two test allocations match in memory. No items have been scored yet.
**What was run.** A memory plan for two allocations of Qwen3-8B at 5.762 GiB, one with 4-bit keys and one with 2-bit keys plus more 4-bit weight layers. Both keep values at 4 bits. Two one-item smoke runs are queued on the cluster: the 2-bit-key allocation with the swap check tests, and the unquantized model.
**Result.** Memory: 5.7613 GiB for the 4-bit-key allocation and 5.7567 GiB for the 2-bit-key allocation, 0.0047 GiB apart; the required gap is at most 0.02 GiB. There are no exact-match or exposure numbers yet.
**Checks.** The memory-match check passed. The block-location check, the no-change shuffle check and the match against the unmodified cache are still queued. Deviations from the prereg: the lookup items are regenerated in HELMET's json_kv format with a new seed, the extreme keys are picked separately for each layer and key-value head, and the no-swap layout is also run as the baseline.
**Caveats.** The first submission of the two smoke jobs was cancelled before it started and then resubmitted. The full 100-item run starts only after the smoke and check outputs have been read.
~~~