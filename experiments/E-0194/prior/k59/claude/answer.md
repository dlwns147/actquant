```
VERDICT: GO
Nobody has published accuracy at a fixed shared cap for lowering recurrent-state heads one at a time, late and on demand, ranked against KV heads by damage still to come per byte. The size is unknown. The first measurement: arm X against N (PM-KVQ schedule, KV only) and G (static GGA+PW) at the same cap.

Closest works
- PM-KVQ, arXiv 2505.18610 (2025-05, v2 2026-07), html §3.1: "Once the memory budget is fully utilized, we apply a bit-width shrinking strategy… in the order of 16, 8, 4, and 2 bits". App. C.8: early tokens kept at higher precision "reduces cumulative quantization error". Shares: start high, lower only at the cap. Differs: KV only. Per-block final widths come from static sensitivity, and the order of lowering is not stated.
- Joint KV+state, arXiv 2611.38968 (2026-11), html §6.7: "Under round-to-nearest the state penalty grows with the decode length… The KV penalty does not change with length". It measures this at two lengths only. Widths are fixed per run and uniform per memory (§2, §8). Shares: the finding, coarsely. Differs: no onset curve, no per-head widths, no schedule.
- GGA+PW, arXiv 2610.39931 (on file): static per-head state widths. Lowering widths over time is absent.
- STEPQuant, arXiv 2609.38169 (abstract only, PDF would not open): "allocates precision according to error magnitude and memory lifetime". Post-training and static. No KV.
- DAMP, arXiv 2608.27513 (abstract only): decay-aware FP16/INT8 per channel, offline, budget for the state alone.

Ids from the files
2505.18610 PM-KVQ: part (KV only, order not set by future damage)
2611.38968: part (growth at 2 lengths; static widths)
2610.39931 GGA+PW: part (static per-head)
2611.01864: part (decay-ranked static bits)
2612.18060 Downshift: part (dynamic KV precision; no state)
2603.08727 ARKV: part (BF16→FP8→evict under cap; KV only)
2611.29497 Gossamer: part (one utility queue under cap; KV only)
2609.38166 LeapQuant: different (fixed re-quantization period)
2612.07603 Run Exact: different (8-bit state only while resting)
2610.15139, 2612.29580, 2611.12127: different (scale feedback; 16-bit rounding)

Is the need real
Yes. SGLang/vLLM give hybrids separate fixed state and KV pools. ReplaySSM (arXiv 2610.13778, NVIDIA) and Nemotron 3 (FP16 with stochastic rounding) handle the state with fixed precision. Nobody trades state bytes against KV bytes over time.

Strongest baseline
PM-KVQ's progressive shrinking, extended to the state at the same cap, plus static GGA+PW state with DP. That pair is your arms N and G. Add a cheaper control: the same queue ranked by static damage per byte. Without it, the onset forecast is not shown to matter.

Settings
- PM-KVQ starts at 16 bit and keeps the first token exact. Here: 8-bit state, 4-bit KV, exact window of 128. The inherited start can shrink the gain from lowering late.
- 2611.38968: error feedback stops the growth with length (§6.7). Leaving it out decides whether the onset finding holds at all. Inherited exclusion.
- Others (W4 AWQ, KIVI codes, sampling, metric): none set otherwise in what I opened.
Seen only in listings or snippets: DAMP, STEPQuant, DASC 2608.30386, thymeed/ssm-state-quantization.
```

Sources:
- [PM-KVQ](https://arxiv.org/html/2505.18610)
- [Joint KV-Cache and Recurrent-State Quantization](https://arxiv.org/html/2611.38968)
- [STEPQuant](https://arxiv.org/abs/2609.38169)
- [DAMP](https://arxiv.org/abs/2608.27513)
- [ReplaySSM](https://arxiv.org/pdf/2610.13778)
- [ARKV](https://arxiv.org/html/2603.08727v1)
- [DASC](https://arxiv.org/pdf/2608.30386)
- [Quantizing Recurrent LMs Is Easier Than You Think](https://arxiv.org/pdf/2611.01864)
- [thymeed/ssm-state-quantization](https://github.com/thymeed/ssm-state-quantization)
- [Nemotron 3 Super](https://arxiv.org/pdf/2604.12374)
