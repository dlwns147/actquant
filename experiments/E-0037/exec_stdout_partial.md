The first runs finished, but the parity check against the real cache failed, so their numbers can't be used. I fixed the probe and resubmitted both runs. They are running now, with no valid results yet.

- **What failed:** the masks and the keys matched the real cache exactly (key max-abs 0.0). The attention-output error against the real cache was well above the 1e-3 limit at layers 0 and 17:

  | Layer | First position | Final position |
  |---|---|---|
  | 0 | 0.051 | 0.061 |
  | 17 | 0.0049 | 0.0038 |
  | 35 | 0.00019 | 0.00027 |

  The other two checks passed: 16-bit with no pruning, and the planted 8-channel case. Source: `results/jobs/20261204-141621_75fbf9_cpu_job.log`.
- **Cause:** even at "16 bits", the cache sends V through the rotated fake-quant once a token leaves the full-precision recent window, one token per decode step (`model/KIVICache.py`, `_update_generation`). The probe was using raw V.
- **Fix:** the probe now builds V the same way the cache serves it at each decode step, and the main error uses that V. The old raw-V error is still saved as `err_rawv`. The parity check now also records the V difference and the raw-V output error, and the 1e-3 limit is unchanged.
- **Resubmitted:** the one-item check is job 1719150 and the full 16-document run is job 1719151; both are running on n82. The first attempt's output files are in `results/run1_rawV/` for reference only.

```exec-report
status: running
gpu_h_used: 0.47
results_dir: experiments/E-0037/results
sanity_test_passed: false
infeasible: false
deviations: ["upstream layers use unquantized KV (clean per-layer inputs, quantized weights)", "16-bit K treated as no quantization", "key group size 128 for all options", "byte cap = per-layer bytes of the 3-bit depth-0 option (undefined in prereg; taken from sibling E-0036)", "byte model from utils/func.py compute_memory", "copy query = bigram (t-1,t) present in prompt", "window mask uses repo bf16 scorer; full/transferred use float32 moments", "one-item check submitted concurrently with full run because of queue wait", "first attempt (jobs 1718838/1718839) failed parity output check because the probe used raw V while KIVIFakeCache round-trips 16-bit V through rotated fake_quant outside the residual window; probe now replays V as the cache does, raw-V error kept as err_rawv; first-attempt outputs archived in results/run1_rawV and superseded"]
changed_files_outside_experiment: ["/login2-data/leesangjun/SJ/actquant/search/tests/rloop/thinkq_mask_probe.py (new; V-replay fix added)"]
summary: "First attempt failed parity (output relative error up to 0.061 vs 1e-3) because of a V-path mismatch with the cache; probe fixed to replay the cache's 16-bit V round-trip; one-item (1719150) and full 16-doc (1719151) reruns started detached."
```

~~~brief
**What changed.** The first E-0037 run (transferred versus full-prompt key-pruning mask) finished but failed its parity check against the real cache, so its numbers are not used. The cause is known and fixed, and both runs were restarted.
**What was run.** Two runs of the probe on Qwen3-8B. The one-item check uses 1 document and layers 0, 17 and 35. The full run uses 16 gov_report documents, 2/3/4-bit keys, 16 to 64 pruned channels, and three ways to pick the channels to prune: the last 32 prompt queries, all prompt queries of the same document, and query statistics borrowed from other documents.
**Result.** No valid result yet. The prereg predicts a full-prompt to transferred error ratio of at least 1.08 at 2-bit keys and 64 pruned channels, and an error reduction of at least 5% under the common memory cap.
**Checks.** The 16-bit no-pruning check and the planted 8-channel check passed. The parity check failed on attention output: the relative error against the real cache was up to 0.061 at layer 0 against a 1e-3 limit, although keys and masks matched exactly. The cache passes even "16-bit" values through a rotated quantize-dequantize step once they leave the recent-token window, and the probe used raw values. The probe now reproduces that step, the limit is unchanged, and the old raw-value error is still saved for comparison.
**Caveats.** Whether the fix makes the parity check pass will only be known when the rerun finishes. The one-item check again runs at the same time as the full run.
~~~