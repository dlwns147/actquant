# Codex: GO
```text
VERDICT: GO — Size unknown. Measure whether remaining-horizon damage per byte changes the optimal downgrade order and improves naturally completed correct answers at equal peak memory over progressive KV compression plus static mixed-precision state allocation.

The proposed steps are (1) switch one head mid-generation, (2) measure subsequent damage by elapsed time and destination width, (3) integrate over remaining generation, (4) rank state and KV downgrades together by loss per reclaimed byte, (5) execute only at capacity.

Closest full texts

[Shin, Joint KV-Cache and Recurrent-State Quantization](https://arxiv.org/pdf/2611.38968), Nov 2026, §6.7 and Appendix Fig. 13. “The KV penalty does not change with length”. Qwen3.5-4B, 256→1,024 decode tokens, KV4 excess NLL +0.001→+0.001, state4 +0.825→+1.187. The broad asymmetry is published. Uniform widths from initialization and different evaluation windows leave the single-head switch response unresolved.

[GGA+PW](https://arxiv.org/pdf/2610.39931), Oct 2026, Appendix B.1. “Head counts in the precision allocation plans.” Table 2 gives 369/139/151/77/32 heads at 2/4/6/8/16 bits for 4B GGA@4. Gradient-weighted global allocation is frozen before generation.

[STEPQuant](https://arxiv.org/pdf/2609.38169), Sep 2026, Appendix B.1. “We inject one quantization error at step 256 and perform the remaining 7,936 updates without further quantization.” Appendix A.2 already evaluates future readout damage. Persistent narrowing changes subsequent injections.

[DAMP](https://arxiv.org/pdf/2608.27513), Aug 2026, p.6. “The selected indices are determined independently for each layer and head and remain fixed throughout inference.” Decay-weighted cumulative risk selects channels offline.

[PM-KVQ](https://arxiv.org/pdf/2505.18610), Jul 2026 revision, §3.1. “Once the memory budget is fully utilized, we apply a bit-width shrinking strategy”. Progressive KV reduction is published. Blocks receive separate budgets.

The need is real. Shin §6.6 reports GSM8K accuracy falling from 60% to 34.5% with eight-bit state alone. Compare against the best joint static split with GGA+PW and progressive PM-KVQ, plus the identical joint queue using settled damage. The latter isolates timing. Neither published result establishes the proposed 18%/92% rates.

Candidate IDs follow. † means project listing only. All five closest PDFs opened.

2611.38968 | part | joint frontier and length asymmetry, uniform precision
2610.39931 | part | gradient-weighted state allocation, frozen
2609.38169 | part | future readout error, isolated injection
2608.27513 | part | cumulative decay risk, fixed channels
2505.18610 | part | capacity-triggered KV shrinking
2505.18610v2 | part | same revised method
2610.15139† | part | recurrent error growth and scale feedback
NeurIPS2026-LCFM-173810† | part | same feedback mechanism
NeurIPS2026:173810† | part | same feedback mechanism
2610.15709† | part | accumulated write loss, correction
2609.30950† | part | Gramian-weighted state damage
2611.01864† | part | temporal error reinforcement
2609.38166† | part | delayed recurrent rounding
2610.29545† | part | periodic state encoding
2609.39185† | part | accumulated error under dither
2609.04490† | part | repeated state write-back damage
2611.12127† | part | state precision affects completion
2612.29580† | part | slow-head precision and stopping
2612.07603† | part | precision switches with activity
2611.07552† | part | heterogeneous state-head ranks
2612.28739† | part | online basis updates, fixed ranks
2608.30386† | part | decay horizon for checkpoints
2602.02195† | part | state-head compression priority
2610.36617† | part | spectral state rank allocation
2609.04098† | different | weight and activation quantization
2611.40077 | different | changes forgetting directly
2612.08134† | different | memory interventions for localization
2612.17776† | different | joint prefix-cache residency
2611.26153† | different | migration and checkpoint scheduling
2609.02029† | part | hybrid KV-head residency
2605.08317† | part | distortion-budget KV decisions
2605.06675† | part | separable KV rate-distortion
2611.29497† | part | utility-ranked compression at capacity
2612.18060† | part | pressure-triggered KV reclamation
2610.18642† | part | sensitivity-budget KV allocation
2612.14202† | part | mixed KV policy execution
2608.23599† | part | graded KV distortion allocation
OpenReview:Ha1JYBbjAn† | part | KV-head sensitivity and scale timing
2609.07966† | part | constrained adaptive KV choice
2610.19605† | part | mixed key precision
2603.08727† | part | adaptive KV memory management
2606.03458† | part | KV error accumulation
2502.04420† | part | static layerwise KV sensitivity
2506.08018† | part | gradient-weighted KV allocation
2612.22714† | part | query-weighted KV distortion
2609.24298† | part | KV bit-rank tradeoff
2608.28911† | part | KV precision priority
2610.03007† | part | future eviction damage
2607.16184† | part | runtime weight/KV memory exchange
2510.10964† | part | joint compression tradeoffs
2402.02750† | different | asymmetric KV codec
rStation:kv_cache_pareto_frontier/9† | different | decode-cost crossover

Settings that matter

Weights — PM-KVQ §4.1.2 uses BF16. W4 interaction unknown.
Items — GGA §5 samples seven benchmarks without baseline-completion filtering. Selection effect unknown.
Sampling, inherited — GGA p.9 matches 1/.95/20, with 100K output. Engine parity unverified.
Cap — Shin §6.2 charges 16 extra residual bits/value. Peak comparison unknown.
Exact window — PM-KVQ preserves first and recent 128 tokens. Isolated effect unknown.
KV codec — PM-KVQ uses asymmetric groups of 128. Hadamard interaction unknown.
State codec — GGA Table 1, PW-S8 raises 4B GGA@4 from 50.92% to 69.83%.
Inherited clipping .5 and lambda .05 — no verified published effect.
Forgetting — [2611.40077](https://arxiv.org/pdf/2611.40077), κ=2 reduces MATH-500 thinking 11.7–18.6%.
PM-KVQ — 16→8→4→2. Table 5 positional scaling 1→4 gains 1.66 AIME points at calibration length 2,048.
GGA — Appendix B uses 32 FP16 pivots. Removal effect unknown.
S — Shin §6.6 feedback raises state6 accuracy 10.5→56%.
Metric — Shin §6.6 reports 48.5% baseline cap hits at 4,096. Natural-end scoring effect unknown.
```

# Claude: GO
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

