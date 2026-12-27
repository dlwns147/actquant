```
VERDICT: GO
Remaining open decision: does a cut schedule that depends on token count and is set per head across
recurrent state and attention K/V beat the best static joint allocation at equal peak memory?
Size unknown: nobody has measured it, so this comparison is the first measurement.

Closest works (full text opened unless marked)
- arXiv:2610.39931 GGA+PW (2026-10, HTML). §4.2.2 Eq.8 builds a per-head cost from a squared
  writeback adjoint times the codec's own rounding residual. Shares the step "estimate damage per head from the deployed codec".
  Differs: GDN state heads only ("full-attention KV caches" excluded, App. B.5). Allocation is
  static: "frozen table" (§4.2.3, B.3). Budget is a mean bit width, not a memory cap. 4B Table 1:
  GGA@44+PW 69.83 vs FP32 75.54. §6 says joint optimisation is future work.
- arXiv:2611.38968 Joint KV/state quant (2026-11, HTML). Eq.14: "b_kv|KV|(T) + b_s|S| ≤ B" is a
  shared cap that depends on T. Differs: two global widths, "uniform group quantization within
  each memory" (§2), set by grid search. The loss is "held at its 512-token value" (§4.4).
  §3.3 says no single policy is optimal across lengths, but no adaptive scheme is built.
  KV4+S8: ΔNLL +0.003. The 4B crossover is about 768 tokens.
- arXiv:2505.18610v2 PM-KVQ (ICLR 2026, HTML). §3.1: "Once the memory budget is fully utilized,
  we apply a bit-width shrinking strategy" (16→8→4→2). Eq.5 is a gradient-weighted sensitivity per
  block. Shares: cuts during decoding under a cap, ranked by estimated damage. Differs: dense
  transformers, one bit choice for each block's K and V together, no recurrent memory, ranking is static.
- arXiv:2609.30950 Low-Bit Recurrent States (HTML). Per-head GDN widths from an observability Gramian,
  recomputed online with an EMA (§3). Layer-mean budget. No KV. Not on file.

Ids from the files
2610.39931 part (static; state only) | 2611.38968 part (per memory, not per head; static) |
2505.18610v2 part (online cuts; dense; per block) | 2608.27513 DAMP part (state only; listing only) |
2609.02029 HeadWiseKV part (per-head windows, static, native state) | 2605.08317 RDKV part (KV only; "streaming re-budgeting" open) |
2608.23599 Geodesia-KV part (one-way page demotion; KV only) | 2603.08727 ARKV part (online BF16/FP8/evict; no state) |
2609.07966 MetaKV part (chosen once at admission) | findings-acl.201 HqeKV part (offline KV search) |
2610.19605 PN-Mix part (keys only) | 2611.07552 SPARE part (static ranks; state) | 2612.28739 FastRebase part (static ranks) |
2612.21564 LoopDelta part (KV codec bits; no state) | 2612.07603 different (active state stays FP32) |
2510.10964 different (dense; strategy level) | 2610.15139, 2611.12127, 2612.29580 different (diagnose damage; no allocation).
None of these is the same: none ranks state heads and K/V heads separately under one cap with cuts
that depend on token count.

Is the need real?
Yes. In 2611.38968 the dominant memory switches at about 768 tokens on 4B, and §3.3 states that a static
policy is suboptimal. Today people fix the widths offline: GGA (+PW) for state, uniform K4 for KV,
or a 2-width grid. Serving engines keep state in BF16. The loss from staying static at 8–16K generated
tokens has not been measured anywhere.

Baseline a plan must beat
GGA+PW per-head state allocation combined with the best static K/V widths from a (b_kv, b_s) grid
(2611.38968). Both are matched at equal packed peak memory over the full generation. PM-KVQ-style
shrink-on-full is the online control.

Not seen in full: DAMP, STEPQuant 2609.38169 (search listing only). The PDF links would not
open; the HTML versions did.
```
