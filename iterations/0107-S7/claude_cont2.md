The full run of E-0036 is finished and analyzed. On 8 held-out documents, the joint choice cut attention-output error by about 55% with the final mask on and by about 54% with it off, so the gain does not disappear when the mask is turned off. All three sanity checks passed.

| Measure | Prereg prediction | Observed (mean over 8 docs) | 95% bootstrap |
|---|---|---|---|
| Gain, final mask on | win ≥ 0.10; refuted < 0.03 | 0.546 | 0.519–0.585 |
| Gain, final mask off | win < 0.05 | 0.539 | 0.512–0.576 |

- **The two choices:** the simple policy came out as 3-bit keys with no pruning in all 36 layers. That means the final mask can't affect its error. The joint choice is 4-bit keys pruned by 32 channels in 22 layers and 3-bit with no pruning in 14.
- **Sanity checks:**
  - (a) 16-bit keys with no pruning give zero error.
  - (b) All 144 comparisons against the real cache match exactly.
  - (c) Noise planted on pruned channels has no effect with the mask on and changes the error by at least 0.198 (relative) with it off.
- **Compute:** 0.688 of the 3 GPU-hours allowed.

I ran the analysis directly on CPU rather than through the job command, since it only post-processes saved results. The engine's file check passes. Full details and every deviation are in `experiments/E-0036/exec_report.md`; the numbers are in `experiments/E-0036/results/summary.json`.

```exec-report
status: done
gpu_h_used: 0.69
results_dir: experiments/E-0036/results
sanity_test_passed: true
infeasible: false
deviations:
  - "Modeled cache bytes come from utils/func.py compute_memory (the prereg names model/KIVICache.py, which has no byte function)."
  - "16-bit key option = keys stored unquantized (masked only); V exact FP16 in scored replay; key group size 128 for every option. No 16-bit option fits the declared cap."
  - "Scored errors use fp32 attention for replay and FP16 reference; parity (sanity b) uses the model's bf16 kernel. fp32 vs bf16 attend differs by 3.9e-4 to 3.6e-3 relative output error."
  - "Parity replay fixed after a failed one-item check (per-step bf16 roll of decode values; bf16 attention kernel). Pre-fix probe kept in code/thinkq_noise_probe.v1.py."
  - "Choices fitted once on docs 0-7 with mask on, scored on docs 8-15 with mask on and off; mask-off refit reported as secondary."
  - "Units in metrics.json/per_unit.jsonl are per-document gains pooled over 36 layers (8 held-out docs)."
  - "Slurm job 1718751 (earlier one-item submission) was cancelled while pending; the engine adopted its record."
  - "Analysis (code/analyze.py) ran locally on CPU, not through the job command (post-processing only)."
changed_files_outside_experiment:
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/thinkq_noise_probe.py (new file)
summary: "16 docs x 36 layers ran; held-out joint gain 0.546 (mask on) and 0.539 (mask off) vs simple policy (3-bit depth 0 everywhere); sanity a, b (144 exact parity checks), c all pass."
```

~~~brief
**What changed.** E-0036 (a test of whether removing quantization noise with the final mask changes the best memory allocation) has run in full. Compared with the simple policy, the joint choice of key bits and prune depth lowers held-out attention-output error by 54.6% with the final mask on and by 53.9% with it off.
**What was run.** We replayed Qwen3-8B's real decode-time key cache on 16 gov_report documents across all 36 layers. Each layer was scored for every combination of key bits (2, 3, 4, 16), prune depth (0 to 64 channels) and final mask (on or off). Two per-layer choices were frozen on documents 0-7 under the same per-layer byte limit, which is the size of 3-bit keys with no pruning. The joint choice picks the bits-and-depth pair with the lowest error. The simple policy takes the depth that works best for 4-bit keys, then the best precision that fits at that depth. Both were scored on documents 8-15.
**Result.** With the final mask on, the gain was 0.546, with a 95% bootstrap interval of 0.519 to 0.585. The prereg's win threshold was at least 0.10, and below 0.03 would refute the claim. With the mask off, the gain was 0.539 (0.512 to 0.576), where the prereg predicted below 0.05. This is one deterministic run over 8 held-out documents. The simple policy came out as 3-bit with no pruning in every layer, so the final mask cannot change its error. The joint choice was 4-bit pruned by 32 channels in 22 layers and 3-bit with no pruning in 14. Refitting on mask-off errors gives the same choices. Seven layers meet the strict per-layer pattern: at 2-bit, a gain of at least 10% with the mask on and under 5% with it off, and no gain at 4-bit.
**Checks.** All three sanity checks passed. 16-bit keys with no pruning give zero error. All 144 comparisons against the real cache match exactly. Noise planted on pruned channels has no effect with the mask on and a relative effect of at least 0.198 with it off. Deviations: the byte model comes from utils/func.py, error scoring uses fp32 attention, and the analysis ran directly on CPU.
**Caveats.** Under this byte limit, 4-bit keys only fit with at least 32 channels pruned, and no 16-bit option fits. The simple policy therefore always falls back to 3-bit with no pruning. Error is measured on attention outputs over 64 decode positions per document, not on task accuracy.
~~~