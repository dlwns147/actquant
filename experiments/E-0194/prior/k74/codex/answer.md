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