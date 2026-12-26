# Codex: GO
```text
VERDICT: GO — Whether a length-conditioned, permanently protected KV prefix improves MATH and ZebraLogic accuracy over both the best feasible static allocation and progressive quantization at equal measured peak memory remains unmeasured; size unknown.

DECISION CHAIN
1. Observe prompt length, planned output length and available cache bytes before decoding.
2. Reserve low-precision storage through the planned last token. Spend the remaining bytes on the earliest contiguous blocks.
3. Freeze their precision assignments throughout generation.
4. Compare long-output accuracy at equal actual peak memory.

CLOSEST WORKS

Kitty (2025-11), §3.1, Table 2
https://arxiv.org/pdf/2511.18643
“Algorithm names ending with an asterisk (*) indicate that the initial 32 tokens are preserved in full precision.”
Qwen3-8B MATH-Algebra rises from 47.29 to 74.92 with this intervention. This establishes substantial prefix protection benefits, using a constant cutoff and additional storage.

PM-KVQ (2026-07 revision), §3.1, Appendix C.8
https://arxiv.org/pdf/2505.18610
“although the KV cache eventually shrinks to Fbit, the first 16K tokens are generated using a higher-precision KV cache.”
Shares horizon-based budgeting and early error mitigation. Previously written entries lose precision. Its block allocation operates across transformer layers.

MultiAlloc (2026-10), §4, Table 1, Appendix D
https://arxiv.org/pdf/2610.18642
“tokens with higher importance scores are stored in high precision”
Static preservation capacities are optimized offline across layers. At 423 MB, MultiAlloc averages 46.35 versus PM-KVQ’s 44.95 across GPQA, GSM8K and LongBench-v2. This leaves the proposed long-generation comparison open.

MetaKV (2026-09), §2.3, Figure 1
https://arxiv.org/pdf/2609.07966
“The accuracy LightGBM then predicts which surviving candidate is most likely to answer correctly.”
Selects a configuration per prompt under predicted peak-memory and latency constraints, without deriving a chronological precision boundary.

Spend Bytes on Breadth (2026-10), §3, Table 2
https://arxiv.org/pdf/2610.05685
“The prompt is kept in full and not counted, for every method.”
Tests decode precision versus retention on MATH500. Its accounting excludes the protected prompt.

LOCAL IDS
† = local listing only. ‡ = PDF inaccessible; HTML opened.

arXiv:2505.18610v2 | part | Progressive historical requantization.
arXiv:2505.18610 | part | Original progressive method.
arXiv:2511.18643 | part | Fixed 32-token protected prefix.
arXiv:2508.04257 ‡ | part | Sink protection; sinks can occur beyond the prefix.
arXiv:2403.01241 † | part | Full-precision reusable pivot prefix.
arXiv:2610.18642 | part | Offline layer and token preservation budgets.
arXiv:2609.07966 | part | Per-request configuration selection.
arXiv:2610.05685 | part | Decode byte budget excludes prompt.
arXiv:2607.16892 † | part | Output-length-based reservation without precision assignment.
arXiv:2510.01290 † | part | Thought-dependent precision; PDF and mirror failed.
arXiv:2610.19605 † | part | Pair-norm-based key precision.
arXiv:2502.04420 † | part | Static layer-wise precision search.
arXiv:2506.08018 † | part | Gradient-based layer allocation.
arXiv:2608.28911 | part | Semantic token ranking.
arXiv:2608.23599 † | part | Attention-driven precision demotion.
arXiv:2605.08317 † | part | Joint rate-distortion eviction and quantization.
arXiv:2605.06675 † | part | Rate-distortion precision allocation.
arXiv:2512.19206 † | part | Query-aware mixed precision.
arXiv:2505.10938 † | part | Outlier-token selection.
arXiv:2612.22714 † | part | Query-calibrated precision.
arXiv:2606.08635 † | part | Per-token transfer precision.
arXiv:2608.07855 † | different | Commit-triggered compression.
arXiv:2612.18060 † | different | Runtime memory reclamation.
arXiv:2612.14202 † | part | Mixed-precision serving infrastructure.
arXiv:2611.29497 † | different | Online utility-based compression.
arXiv:2603.08727 † | different | Online importance-based management.
arXiv:2605.23200 † | different | Attention-mass-based retention.
arXiv:2609.32663 † | different | Relative-distance retention.
arXiv:2402.02750 † | part | Low-bit cache with recent residual buffer.
arXiv:2609.37988 † | part | Context-dependent compression selection.
arXiv:2510.10964 † | part | Memory-optimal reasoning configurations.
OpenReview:b6qQmQ2F13 † | part | Weight, cache and reasoning-budget tradeoffs.
rStation:kv_cache_pareto_frontier/1 † | part | Question-guided high-precision pages.

NEED AND DECISIVE TEST

Memory-constrained reasoning deployments have a demonstrated accuracy problem. Kitty measures a 27.63-point recovery, but that cannot establish the incremental benefit of choosing prefix length.

Compare against tuned fixed-prefix KIVI, MultiAlloc, progressive-only PM-KVQ and full PM-KVQ. Include metadata, buffers and transient allocations in measured peak bytes.

Crucially, the proposed policy itself belongs to the static family for each fixed horizon. It cannot beat an exhaustive per-request static oracle containing it. Specify whether the competing static plan is shared across requests. The actionable question is whether conditioning on lengths improves that shared policy and beats progressive decoding.
```

# Claude: GO
```
VERDICT: GO — Nobody has measured the accuracy, at equal measured peak memory, of fixing extra
precision on the earliest blocks for the whole decode, against either PM-KVQ (which ends long
traces at a uniform low width, apart from 128 sink/recent INT16 tokens) or the best static plan
that fits at the last token. Size unknown, so that comparison is the first measurement.

Closest works
- PM-KVQ, arXiv:2505.18610v2 (ICLR'26; v2 2026-07), full HTML opened. §3.1: "we initially store
  the KV Cache in 16-bit … gradually decreasing them in the order of 16, 8, 4, and 2 bits" once
  the budget is used. §4.1.2: "first and most recent 128 tokens in INT16". App. C.8: for >16K
  outputs "the KV cache eventually shrinks to Fbit … the first 16K tokens are generated using a
  higher-precision KV cache." Table 2 (Qwen-7B, 2-bit, BS=40): AIME24 40.00 vs KIVI 32.08.
  Shared: a budget computed from the maximum length, and blocks at mixed widths. Differs at the
  decide step: its widths change over time and old tokens drop to the floor. No ablation of a
  static positional plan at equal peak; it tested no MATH or ZebraLogic.
- IntactKV, arXiv:2403.01241 (2024-03), and KVSink, arXiv:2508.04257 (2025-08). Both keep a few
  pivot/sink tokens at full precision. That is part of the idea: a handful of tokens, not a
  block count chosen from prompt length, output length and budget.
- BreadthKV, arXiv:2610.05685 (2026-10), abstract only: one bit-width per model and budget,
  chosen by a 60-problem calibration, traded against token count. No positional plan.
- ARKV, arXiv:2603.08727, and Gossamer, arXiv:2611.29497: notes only, full text not opened.
  Online BF16/FP8 demotion or a 75/25 split by importance under a cap; neither is a fixed prefix
  plan.

Ids from the files
- 2505.18610v2 / 2505.18610 PM-KVQ: part (decide step: time-varying vs fixed)
- 2403.01241 IntactKV: part (scale and what sets it)
- 2508.04257 KVSink: part (same as IntactKV)
- 2603.08727 ARKV: part (online demotion)
- 2611.29497 Gossamer: part (utility-driven)
- 2608.23599 Geodesia-KV: part (one-way demotion of pages by attention mass; perplexity only)
- 2609.07966 MetaKV: part (one config picked at admission; precision by method, not position)
- 2502.04420 KVTuner, 2610.19605 PN-Mix, 2612.22714 DEFECT: different (layer/channel axis)
- 2510.01290 ThinKV: different (by thought type)
- 2607.16892 output-length reservation, 2607.05316 remaining-length probe: different (they
  supply the length input, not the allocation)
- 2607.28495 Stage-Replay: different (prefix precision used as a control, not as a plan)

Is the need real
Yes. PM-KVQ exists because long-CoT serving on a fixed GPU must cap KV bytes; its Table 2
fixes GPU and batch size. Today practitioners run PM-KVQ, or KIVI at the width that fits.
Nobody reports peak memory measured on the device; PM-KVQ derives its budget from max context.

Baseline to beat
PM-KVQ (code: github.com/thu-nics/PM-KVQ) at the same measured peak, with its block allocation
on. Also the best static plan with sink/recent INT16 that fits at the last token. One
confounder: PM-KVQ's own long-output gain may already come from early tokens being written at
high precision.

Only in listings: MixKVQ (2512.19206), "Hold Onto That Thought" (2512.12008).
```

Sources: [PM-KVQ v2](https://arxiv.org/html/2505.18610v2), [PM-KVQ code](https://github.com/thu-nics/PM-KVQ), [BreadthKV](https://arxiv.org/abs/2610.05685), [IntactKV](https://arxiv.org/abs/2403.01241), [KVSink](https://arxiv.org/abs/2508.04257), [MixKVQ](https://arxiv.org/pdf/2512.19206), [Hold Onto That Thought](https://arxiv.org/html/2512.12008v1), [Not All Bits Are Equal](https://arxiv.org/html/2510.10964v1), [Quantize What Counts](https://arxiv.org/html/2502.15075v3)

