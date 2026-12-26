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
