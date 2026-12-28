# Codex: GO
```text
VERDICT: GO
Whether phase-conditioned state promotion improves naturally completed correct answers over the best fixed allocation at equal peak memory remains unmeasured. Size unknown.

Closest works (full texts)

Shin, November 2026 — https://arxiv.org/pdf/2611.38968
§3, p.6: “The frontier at long context therefore shows how the memory axis moves, not how the loss changes with T.” Joint state/KV budget and precision grid already exist. Loss is measured at 512 tokens. No within-generation reallocation.

GGA+PW, October 2026 — https://arxiv.org/pdf/2610.39931
§5, p.9: “each combination uses the frozen precision configuration at its corresponding nominal budget.” Gradient-priced recurrent heads and buffered writes already exist. Table 1 gives 69.83 versus STEP+PW 63.67 on 4B. No phase-dependent prices.

PM-KVQ, July 2026 revision — https://arxiv.org/pdf/2505.18610
§3, p.4: “decreasing them in the order of 16, 8, 4, and 2 bits.” Online budget-triggered demotion and sensitivity allocation already exist. Only KV participates.

StateTier, December 2026 — https://arxiv.org/pdf/2612.07603
§3.2: “Each running request owns exactly one fp32 state.” Compression followed by higher-precision recurrence already exists. Table 1, Qwen3.5-9B MATH-500, INT8 resting costs 0.6±0.9 points versus 11.1±1.2 for BF16 running. Changes precision on restoration, never by reasoning phase.

Cannot Forget, Cannot Stop, December 2026 — https://arxiv.org/pdf/2612.29580
Table 1: “Slowest 10% 77 +2.6 −3.0 88 [77, 99]”. Protecting slow heads throughout removes 88% of excess budget hits on 9B. Appendix D, Table 11 finds BF16 reduces log p(</think>) by 1.87 nats at the FP32 stop. This directly challenges delaying protection until answering.

IDs (arXiv unless indicated; † project listing only)

2611.38968 | part | joint static grid
2610.39931 | part | frozen head allocation
2505.18610v2 | part | progressive KV demotion
2505.18610 | part | earlier PM-KVQ version
2612.07603 | part | restoration-triggered promotion
2612.29580 | part | continuous slow-head protection
2609.38169 | part | lifetime pricing fixed across requests
2608.27513 | part | offline decay-sensitive channel selection
2510.01290 | part | thought-dependent KV precision; HTML opened, PDF inaccessible
2611.12127† | part | rounding throughout generation
2611.37751† | part | termination-sensitive expert protection
2611.14418† | part | uncertainty-triggered weight promotion
2605.20315† | part | prefill/decode precision switch
2612.18060† | part | workload-driven KV demotion
2603.08727† | part | online KV demotion and eviction
2610.18642† | part | budgeted KV sensitivity
2502.04420† | part | calibrated layer precision
2605.08317† | part | joint eviction and KV precision
2605.06675† | part | rate-distortion KV allocation
2612.21564† | part | coupled codec allocation
2611.07552† | part | calibrated state ranks
2612.28739† | part | online state compression, fixed ranks
2610.36617† | part | spectral state allocation
2609.30950† | part | propagated state damage
2610.15709† | different | write preservation
2610.29545† | different | periodic rounding
2608.30386† | different | checkpoint compression
2611.40077† | different | changes forgetting
2610.14754v2† | different | state guides KV eviction
OpenReview:b47jrUdTcU† | different | state guides KV retention
2609.27470† | different | state guides video eviction
2609.02029† | different | fixed KV residency
2610.11245† | different | retained refinement bits
2611.28171† | different | adaptive reads
rStation:kv_cache_pareto_frontier/1† | different | retained host copy enables promotion

Need and decisive comparison

Hybrid serving operators already split memory, compress checkpoints and protect sensitive running state. Widening reduces subsequent rounding error but cannot recover lost history. A request that never emits </think> cannot benefit from answer-time promotion.

Compare against jointly optimized, phase-blind GGA+PW plus progressive PM-KVQ, including continuous slow-head protection. Match codecs, forgetting, actual packed peak and sampling. First measure paired natural-end correctness, boundary-reaching probability and post-boundary success separately. Include a timing-shuffled promotion control to isolate phase information.

Settings

Items — completion-selected development data require fresh locked evaluation.
Sampling — inherited engine settings unverified.
Cap — charge temporary buffers and transitions; ledger alone insufficient.
Exact window — PM-KVQ p.3 additionally protects the first token; isolated effect unknown.
State — GGA+PW p.9 retains 32 FP16 heads; isolated effect unknown. Inherited correction parameters unverified.
Forgetting — 2611.40077† doubles decay, shortening MATH-500 traces 11.7–18.6%.
N — published widths 16/8/4/2; reduced menu and omitted scaling have unknown combined effect.
G — published head menu and pivots differ; recalibrate under actual bytes.
S — §3 charges 16 additional residual bits per state value; exclude infeasible configurations.
Weights, shared KV code and natural-end metric — retain as specified.
```

# Claude: GO
```
VERDICT: GO. Nobody has published a per-head recurrent-state width that goes back UP during one text, by phase, paid for from the same cap as the KV cache. The gain over a fixed per-head GGA+PW plan at equal bytes is size unknown, so the first thing to measure is each head's damage per token in thinking versus answer at 2–8 bit with PW. The closest published evidence points against the planned direction (2612.29580 App. C, below).

Closest works
- arXiv 2610.39931 GGA+PW (2026-10, HTML): "GGA determines head bit widths and FP16 pivots offline… Deployment directly uses the frozen… bit-width table" (§4.1, §4.2.3); "the bit width of every head [is] frozen" (B.5). KV is left out of the accounting. Shared: per-head state widths with PW. Differs at: widths never change, no phase.
- arXiv 2612.29580 (2612): "slowest 10% of heads in fp32 removes most of the degradation" (§4.3). "Across nine of the ten models, bf16's excess budget hits occur while still thinking". Answers cut after </think> "change by less than 1 point" (App. C, Tab. 10). Shared: slow heads, damage split by phase. Differs at: bf16 only, no schedule. It puts the slow-head damage in thinking, where the plan holds them at 2 bit.
- arXiv 2510.01290 ThinKV (2025-10, ICLR 2026): "We assign R, E, and T thought tokens to 8-, 4-, and 2-bit" (§4.2), used as R4E4T2 (§6.3). A width is set once when the token is written and never re-quantized. Shared: precision chosen by text phase. Differs at: KV only, no upward change, no recurrent state.
- arXiv 2505.18610 PM-KVQ (v2 2026-07): KV bits step down over time under a memory limit. Shared: widths that change over time under a cap. Differs at: only downward, no state.
- Zenodo 19500668 (2026-04, landing page only): a think/answer bit gap for KV, fixed allocation, no state.

Ids
2610.39931 part (static widths) | 2612.29580 part (phase of damage) | 2510.01290 part (KV, one-way) | 2505.18610 part (downward only) | 2612.18060 Downshift part (KV demote only) | 2603.08727 ARKV part (online KV demote) | 2607.16184 PagedWeight part (runtime weight precision vs KV, no schedule within one generation) | rStation/1 part (upgrades KV pages from a host copy, not state) | 2611.38968 different (uniform, static) | 2611.12127 different (16-bit state, from token 0) | 2510.08525 RLKV different (fixed heads) | 2609.02029 different | 2612.28739, 2611.07552 different (rank, not width) | 2610.15709, 2610.15139, 2611.01864 different (codec) | 2604.12374, 2606.15007 different (SR at 16 bit)

Is the need real: yes. Hybrid servers keep the running state in fp32 or bf16. arXiv 2612.07603 (abstract only) says compressing it "costs up to 11 points" and keeps it fp32 inside one pool shared with KV.

Strongest baseline to compare with: GGA+PW at fixed per-head widths at the same cap (arm G). Also a reversed schedule: wide state early, while KV is small, narrowing as the cap binds. That is PM-KVQ's logic, and it spends bytes when they are free. Raising width at the answer start spends them near the KV peak.

Settings
- Sampling temperature 1 / top_k 20 / top_p .95: the model card, OPEN in your notes until read off the code.
- PW queue m=8, FP8: 2610.39931 B.4 (inherited).
- Exact first token: PM-KVQ keeps it besides the window; the effect inside our setup was not measured.
- Running state fp32: 2612.07603 (up to 11 pts lost when compressed); 2612.29580: fp32 on the slowest 10% of heads recovers most of the bf16 loss.
- Others (W4 AWQ, KIVI+Hadamard, cap by ledger, natural-end metric): no published work found that sets them otherwise.

Seen only in a listing or abstract: Zenodo 19500668, 2612.07603, 2610.05685, DAMP 2608.27513. The 2610.39931 PDF would not parse, so I read the HTML version.
```

Sources:
- [ThinKV](https://arxiv.org/html/2510.01290)
- [GGA+PW 2610.39931](https://arxiv.org/html/2610.39931)
- [2612.29580](https://arxiv.org/html/2612.29580)
- [Think Less, Store Smarter (Zenodo)](https://zenodo.org/records/19500668)
- [Run Exact, Rest Compressed](https://arxiv.org/abs/2612.07603)
- [Spend Bytes on Breadth](https://arxiv.org/abs/2610.05685)
- [DAMP](https://arxiv.org/pdf/2608.27513)
- [2611.38968](https://arxiv.org/pdf/2611.38968)

