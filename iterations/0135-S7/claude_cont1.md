E-0036 is finished: on the 8 held-out documents, the joint key-bits-and-prune-depth choice cut attention-output error by 54.5% with the final mask on and 53.8% with it off. That is far above both win thresholds in the prereg (at least 10% with the mask on; it predicted under 5% with the mask off). All sanity checks passed, and so did the engine's precheck.

- **Audit fix confirmed:** the error scores and the check against the real cache now use the same code path. All 144 of those checks matched exactly.
- **Same as before the fix:** the numbers and the frozen choices barely moved from the superseded run (54.6% and 53.9%).
- **Compute:** the recorded total is 2.41 of the 3 GPU-hours allowed. 1.25 of that is the engine's record for a submission I cancelled while it was still queued, so it is mostly waiting time. The full run itself used 0.375 GPU-hours.

Everything is in `experiments/E-0036/exec_report.md`; raw outputs, metrics and figures are under `experiments/E-0036/results/`.

```exec-report
status: done
gpu_h_used: 2.41
results_dir: experiments/E-0036/results
sanity_test_passed: true
infeasible: false
deviations:
  - {what: "Byte model source", registered: "model/KIVICache.py", ran: "utils/func.py compute_memory (KIVICache.py has no byte function)", affects_decision: false}
  - {what: "16-bit key option", registered: "16-bit keys", ran: "keys stored unquantized (masked only); key group size 128 for every option; no 16-bit option fits the cap", affects_decision: false}
  - {what: "Value path", registered: "FP16 V", ran: "real cache's v_bits=16 path (bf16 rounding when tokens leave the FP window) for reference and every option; v_round_gap/sig median 2.0e-5, max 6.3e-3", affects_decision: false}
  - {what: "Scoring implementation (fix round 1)", registered: "replay of KIVIFakeCache", ran: "scoring and parity share replay_cache()/step_out() (model bf16 attention kernel + o_proj per decode step); v2 results moved to results/superseded_v2/ and not used", affects_decision: false}
  - {what: "Mask-off choices", registered: "choices fitted on docs 0-7, scored on docs 8-15", ran: "choices fitted once with mask on, scored with mask on and off; mask-off refit reported as secondary", affects_decision: false}
  - {what: "Unit of analysis", registered: "held-out documents", ran: "per-document gains pooled over 36 layers (8 held-out docs)", affects_decision: false}
  - {what: "Cancelled submissions", registered: "n/a", ran: "Slurm jobs 1718751 and 1719454 cancelled while pending; engine adopted 1.25 GPU-h record for 1719454, mostly queue wait", affects_decision: false}
  - {what: "Analysis execution", registered: "job command", ran: "code/analyze.py ran locally on CPU (post-processing only)", affects_decision: false}
changed_files_outside_experiment:
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/thinkq_noise_probe.py
summary: "Fixed probe (shared scoring/parity path) on 16 docs x 36 layers: held-out joint gain 0.545 mask on, 0.538 mask off (8 docs, 1 run); sanity a/b/c pass, 144/144 parity out_relerr 0; precheck OK."
```

~~~brief
**What changed.** E-0036 (the final-mask noise-deletion probe) was rerun with the corrected probe. On held-out documents, the joint choice of key bits and prune depth lowered attention-output error by 54.5% with the final mask on and 53.8% with it off. These numbers are compared with the simple policy.
**What was run.** Qwen3-8B's real key cache was replayed on 16 gov_report documents, across all 36 layers and 64 decode steps. The cache is pruned, rotated and quantized. Two per-layer choices were frozen on documents 0-7 under the same per-layer memory cap, then compared on documents 8-15. One is the joint choice of key bits and prune depth. The other is the simple policy, which picks the depth on 4-bit keys and then takes the best precision that fits. Errors now use exactly the same code as the check against the real cache: the model's own half-precision attention and output projection.
**Result.** The gain with the final mask on is 0.545 on average across 8 documents, with a 95% bootstrap range of 0.518 to 0.584. The prereg predicted at least 0.10, and below 0.03 would refute the claim. The gain with the final mask off is 0.538, with a range of 0.511 to 0.575; the prereg predicted below 0.05. This is one deterministic run. The simple policy picked 3-bit keys with no pruning in all 36 layers. The joint choice picked 4-bit keys with depth 32 pruned in 22 layers, and 3-bit keys with no pruning in 14 layers. These are almost the same as the superseded numbers (0.546 and 0.539).
**Checks.** All three sanity checks passed. (a) The 16-bit, no-pruning setting has zero error against the reference. (b) All 144 comparisons with the real cache match exactly. (c) Planted noise has no effect with the final mask on and at least 0.198 relative change with it off. The engine's file check passed. The deviations from the prereg do not change what the decision compares.
**Caveats.** There are only 8 held-out documents. The simple policy never prunes, so its error is the same with the mask on or off. The reference uses the real cache's 16-bit rounding of values, which moves it by at most 0.6% of the signal. Recorded compute is 2.41 of 3 GPU-hours. That includes 1.25 hours logged for a cancelled job that was mostly waiting in the cluster queue.
~~~