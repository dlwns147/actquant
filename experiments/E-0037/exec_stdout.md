E-0037 (transferred query statistics vs the same document's full-prompt ThinK key mask) finished. The transferred mask did no better: the ratio landed below the kill threshold, and all three sanity checks passed, including the parity check that had failed in the first attempt.

- **Primary ratio:** on the 8 held-out documents (2-bit keys, 64 channels pruned), the full-prompt mask's error over the transferred mask's error was **0.998** (median over 36 layers). The bootstrap 95% interval is 0.983–1.015. The prereg's win needs at least 1.08 and its kill fires at 1.03 or below.
- **Switch gain:** **0.0059**, against the 0.05 needed to win (interval −0.016 to 0.028). Under the common memory cap, all 36 layers picked the same option for every mask source, so the transferred mask never changed a choice.
- **Parity fixed:** the probe now feeds V (the cached values) the way the real cache does, and the attention-output error against the real cache is at most 2.2e-4, within the 1e-3 limit.
- **One fix after the run:** `code/analyze.py` failed to write its summary because of a numpy integer type; I cast it to a plain integer. No numbers changed.

The engine's file check passes. Measured compute is 0.716 GPU-hours against a 3 GPU-hour cap. Full tables and exact commands are in `experiments/E-0037/exec_report.md`.

```exec-report
status: done
gpu_h_used: 0.716
results_dir: experiments/E-0037/results
sanity_test_passed: true
infeasible: false
deviations: ["upstream layers use unquantized KV (clean per-layer inputs, quantized weights)", "16-bit K treated as no quantization", "key group size 128 for all options", "byte cap = per-layer bytes of the 3-bit depth-0 option (undefined in prereg; taken from sibling E-0036)", "byte model from utils/func.py compute_memory", "copy query = bigram (t-1,t) present in prompt", "window mask uses repo bf16 scorer; full/transferred use float32 moments", "one-item check submitted concurrently with full run because of queue wait", "first attempt (jobs 1718838/1718839) failed parity output check (raw V vs cache's rotated 16-bit V round-trip); probe fixed to replay V as the cache serves it, raw-V error kept as err_rawv; first-attempt outputs archived in results/run1_rawV and superseded", "analyze.py: cast numpy int64 doc indices to int for JSON serialization (no numeric effect)", "switch_gain uses options frozen per layer on calibration docs 0-7 and scored on docs 8-15; it can be nonzero without an option switch, and here 0/36 layers switched"]
changed_files_outside_experiment: ["/login2-data/leesangjun/SJ/actquant/search/tests/rloop/thinkq_mask_probe.py (new; V-replay fix added)"]
summary: "Rerun passed all sanity checks (parity out relerr <= 2.2e-4); transfer_vs_full_ratio_cont p64_k2 = 0.998 (CI 0.983-1.015) vs win >=1.08 / kill <=1.03; switch_gain = 0.0059 (CI -0.016-0.028) vs >=0.05; 0/36 layers switched option."
```

~~~brief
**What changed.** E-0037 (a key-pruning mask built from other documents' query statistics, compared with the same document's full-prompt mask) finished. On held-out continuation queries the two masks gave the same error: the error ratio was 0.998, and the memory-capped option choice did not change in any layer.
**What was run.** A probe on Qwen3-8B with quantized weights and rotated keys and values. It used 16 gov_report documents, each with an 8,192-token prompt and 64 continuation queries scored after it. It compared three ways to choose which key channels to prune: the last 32 prompt queries (what ThinK does), all prompt queries of the same document, and query statistics borrowed from other documents. Each was tested at 2, 3 and 4 key bits and 16 to 64 pruned channels of 128. Options were chosen under a common memory cap on documents 0–7 and scored on documents 8–15.
**Result.** At 2-bit keys and 64 pruned channels, the full-prompt mask's error divided by the borrowed-statistics mask's error was 0.998 (median over 36 layers; 95% bootstrap interval 0.983 to 1.015). This is one deterministic run over 8 evaluation documents, with no seeds. The prereg predicted at least 1.08 for a win and set 1.03 or below as the kill. Under the memory cap, the error reduction was 0.6% against the predicted 5% or more, and 0 of 36 layers chose a different option. Across the other bit widths and depths, the ratio stayed between 0.986 and 1.017.
**Checks.** All three sanity checks passed. A 16-bit run with no pruning had zero error. The parity check against the real cache had matching masks and keys, and an attention-output relative error of at most 0.00022 against a 0.001 limit. In the planted 8-channel case, the scorer picked the mask that enumeration found best. The first attempt had failed parity because the probe did not reproduce the cache's handling of values, and its outputs are superseded. Deviations: the byte cap was taken from the sibling experiment because the prereg did not define it, and the one-item check ran at the same time as the full run.
**Caveats.** Only 8 evaluation documents at one context length were used. No layer chose a 2-bit option under the cap, so the primary 2-bit ratio describes options the allocator did not use.
~~~