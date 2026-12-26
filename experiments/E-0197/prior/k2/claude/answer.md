```
VERDICT: GO — nobody has measured what a fixed rule of "prompt and earliest blocks at high bits, later blocks at low bits" gains over the best static plan that fits at the last token, at equal measured peak, on MATH or ZebraLogic. Size unknown, so that comparison is the first measurement.

Steps: (1) the cache budget is fixed by peak at the last token; (2) a uniform static plan leaves capacity unused early in the generation; (3) a fixed rule by block position spends that capacity on the prompt and the earliest tokens; (4) blocks are never requantized, so later blocks land below the uniform width; (5) the judge is long-output accuracy at equal measured peak.

Closest works:
- PM-KVQ, arXiv 2505.18610v2 (2025-05, revised 2026-07), §3.1: "we initially store the KV Cache in 16-bit format…", "Once the memory budget is fully utilized, we apply a bit-width shrinking strategy". The shrink applies to "the existing KV Cache". App. C.8: "the first 16K tokens are generated using a higher-precision KV cache". It shares steps 1–3. It differs at step 4: everything is requantized down to the final width (Fbit), so there is no permanent split by position. It has no ablation of progressive versus static Fbit (only shrink variants, Table 4). It uses fake quantization and an analytical memory function (§3.2), with no measured peak. Its "up to 8%" gain over KIVI mixes block allocation and calibration into that number.
- Geodesia-KV, arXiv 2608.23599 (2026-08), §3.3: "assigns higher bit depths to blocks with large attention mass". Precision becomes "immutable" after a block leaves the recent window. It shares one-way, fixed-once precision per block. It differs at step 3 (attention decides, not position). It is judged by teacher-forced perplexity only.
- MultiAlloc, arXiv 2610.18642 (2026-10), Table 1: 46.35 vs PM-KVQ 44.95 at "423 MB". Allocation is by layer plus top-k by key norm. Position is not a criterion. No measured peak.
- KVSink / IntactKV: they keep sink and pivot tokens at full precision. That is a position rule covering only the first few tokens (part of step 3).

On file:
2505.18610v2 PM-KVQ | part | step 4 (requantizes to uniform; no static-vs-progressive arm)
2608.23599 Geodesia-KV | part | step 3 (attention, not position)
2610.18642 MultiAlloc | different | step 3 (layer + importance)
2508.04257 KVSink | part | step 3 (sinks only)
2403.01241 IntactKV | part | step 3 (pivot prefix only)
2609.07966 MetaKV | part | step 1 (peak-KV, one whole-prompt config)
2612.18060 Downshift | part | step 4 (dynamic reclaim, serving)
2611.10096 Coordinated MP-KVQ | part? | listing only, not opened
2603.08727 ARKV | different | step 3 (importance)
2611.29497 Gossamer | different | step 3 (utility actions)
2502.04420 KVTuner | different | step 3 (by layer)
2510.01290 ThinKV | different | step 3 (by thought type)
2609.03430 Random Attention | different | eviction; keeps prompt
2604.04921 TriAttention | different | eviction

Is the need real: yes. PM-KVQ's App. C.8 relies on early high precision to explain its long chain-of-thought (CoT) gains, and §3.1 says reasoning KV is budget-bound. Today people use PM-KVQ's progressive shrink, or KIVI or KVTuner at one width with sink and recent-window protection. Neither is checked at measured peak.

Arms a plan must include: PM-KVQ progressive shrink, and the best static per-layer plan (KVTuner-style) with KIVI-style sink and recent tokens in FP16. All arms need measured peak and the same packed kernels.
```

- I couldn't open the full PDFs of PM-KVQ or Block-GTQ (arXiv 2606.24033). I read PM-KVQ through its HTML version, and Block-GTQ appears only as a search listing.
- HyQuant and SpectrumKV appeared only as search listings, both importance-based.
- The arXiv 2611.10096 line is from the file note only.

Sources: [PM-KVQ](https://arxiv.org/html/2505.18610v2), [MultiAlloc](https://arxiv.org/pdf/2610.18642), [Geodesia-KV](https://arxiv.org/html/2608.23599), [Block-GTQ](https://arxiv.org/pdf/2606.24033), [SpectrumKV](https://arxiv.org/pdf/2606.08635), [HyQuant](https://arxiv.org/pdf/2608.27875), [Adaptive on-device KVQ](https://arxiv.org/html/2604.04722v1)
