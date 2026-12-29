```
VERDICT: GO
No published method ranks a hybrid's per-head choices across state width, KV width, key-row
eviction and rotated-basis rank by damage per byte freed, and none adjusts state damage for the
error in the head-output direction. How much this adds over GGA+PW plus uniform 2-bit KV is size
unknown, so that is the first measurement. One hint it matters: KV-COBRA §7 finds the
surrogate, not the solver, is the limit (exact DP cut summed distortion 12–16 % but raised
PPL ~0.5).

Closest works
- KV-COBRA, arxiv.org/html/2609.24298 (2026-09), §3.2–3.3: per head, picks rank r and bits
  b=round(B/r); across heads it "redistributes so that every head sits at the same marginal
  distortion". Basis reordered by attention-KL. Same: bit vs rank per head in a rotated
  basis. Differs: KV only (dense GQA), no eviction, no state.
- GGA+PW, arxiv.org/html/2610.39931 (2026-10), §4.2.2 Eq. 8: C = Σ‖G^wb ⊙ ΔS^(b)‖²_F,
  "diagonal sensitivity weighting"; App. B.5 leaves out the full-attention KV. Same: per-head
  state damage plus DP (our "existing estimate"). Differs: no direction term, no KV actions.
- Joint KV+state quantization, arxiv.org/html/2611.38968 (2026-11), §2: "uniform group
  quantization within each memory"; §7.2 leaves mixed precision to future work. Same: one
  budget split between KV and state. Differs: one width per memory, no per-head choice.
- Gossamer, arxiv.org/html/2611.29497 (2026-11), §III-D Eq. 8: picks the action "with the
  highest (least negative) utility" among evict, merge and quantize. Utilities are not divided
  by the bytes they free. Differs: KV only, per token.
- Seen only in listing/abstract: HqeKV (FP16 / 3 quant levels / evict per KV pair) and
  RDKV 2605.08317 (eviction = 0 bits, reverse water-filling). Both KV only.

Ids
2609.24298 part (cross-memory step) | 2610.39931 part (direction, KV) | 2611.38968 part (per head)
2611.29497 part (per byte, state) | 2603.08727 ARKV part (state) | 2026.findings-acl.201 HqeKV part (listing)
2605.08317 part (abstract) | 2611.07552 SPARE part (state rank only) | 2612.28739 part (state rank only)
2609.02029 different (residency only) | 2609.26621 part (output-head direction explains flips; not allocation)
2606.19558 part (KLD misranks; no allocator) | 2609.25916 CASA part (scalar-proxy distortion; weights only)
2610.15139, 2610.15709, 2610.36617, 2609.33051, 2612.12939, 2502.04420, 2610.19605, 2612.22714,
2608.05326, 2510.10964, 2612.04275: different (one memory or one action)
QBitDelta (Research Square; listing only, page would not open): part (per-GDN-head bits, KL)

Is the need real: yes. Serving engines (SGLang unified arena, JustFit) share one memory pool
across KV and state. What people do today is use uniform widths or a split chosen from a grid
(2611.38968), or GGA+PW for state only.

Strongest comparison: GGA+PW with DP over the bytes left beside 2-bit KV (arm G, which equals
2611.38968's plan on our menu). Add a KV-COBRA-style equal-marginal bit/rank split for the KV side.

Settings
- Exact window: Kitty (2511.18643) keeps the first 32 tokens FP16, +8.28 avg; PM-KVQ keeps the
  first token. Our K 0–127 covers sinks. Inherited (user KIVI).
- KV code: KIVI uses per-channel K / per-token V; Kitty says key bits beat value bits; KVTuner
  picks K/V pairs per layer. Hadamard + random signs is ours; uniform K=V widths inherited.
- State codec: 2611.38968 error feedback, 6-bit GSM8K .105→.560. Omitted (bytes). Nemotron
  uses stochastic rounding. PW inherited.
- Weights W4: KV Pareto (2512.01953) at AWQ-4 chose K8V8 on 7B, K4V4 on 3B. Inherited.
- Metric: 2611.12127 shows state rounding lengthens output ×1.265, so the natural-end metric matters.
- Sampling, items, cap: no published work sets these otherwise.
```

Sources: [2611.38968](https://arxiv.org/html/2611.38968), [2609.24298](https://arxiv.org/html/2609.24298), [2611.29497](https://arxiv.org/html/2611.29497), [2610.39931](https://arxiv.org/html/2610.39931), [2605.08317](https://arxiv.org/abs/2605.08317), [QBitDelta](https://www.researchsquare.com/article/rs-12098009/v1), [HqeKV](https://aclanthology.org/2026.findings-acl.201.pdf), [ARKV](https://arxiv.org/html/2603.08727v1), [JustFit](https://arxiv.org/pdf/2609.17475), [SGLang unified memory](https://www.lmsys.org/blog/2026-11-11-unified-memory), [MixedDimKV](https://arxiv.org/pdf/2603.20616), [HeadWiseKV](https://arxiv.org/pdf/2609.02029)
