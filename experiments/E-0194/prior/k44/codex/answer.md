```text
VERDICT: GO — Whether termination-calibrated forgetting preserved across low-bit widths improves answer accuracy under a fixed joint memory cap over existing allocation methods remains unmeasured (size unknown).

Closest works, full texts opened

[Cannot Forget, Cannot Stop](https://arxiv.org/pdf/2612.29580), Dec 2026. §3, Algorithm 1: “Our deterministic store avoids rounding decay altogether by factorizing each head’s state as S = cU”. Table 11 measures closing-token log-probability changes on identical prefixes (−1.87 nats for Qwen3.5-9B). Table 16 shows shortening the slowest 10% of heads improves accuracy 7.5 points. This nearly anticipates the mechanism, but selects heads by decay speed and tests 16-bit stores.

[Forget Faster, Think Shorter](https://arxiv.org/pdf/2611.40077), Nov 2026. §2: “one factor, shared by all heads and set by hand”. Doubling decay cuts MATH-500 thinking 11.7–18.6% (Table 3). No individual termination-based calibration.

[DAMP](https://arxiv.org/pdf/2608.27513), Aug 2026. §5.1: “The score favors key channels with large local quantization errors and weak subsequent decay.” Allocates precision using existing forgetting, without choosing or correcting it.

[Global Gradient-aware Allocation](https://arxiv.org/pdf/2610.39931), Oct 2026. §4.2.3: “Both stages are solved by global dynamic programming”. Already solves discrete head allocation using future-loss sensitivity. Table 7 reports 69.83% versus STEP’s 63.67% at approximately 5.79 bits/value on 4B.

[Joint KV-Cache and Recurrent-State Quantization](https://arxiv.org/pdf/2611.38968), Nov 2026. §2: “leave the composition with intra-memory schemes to future work.” Equation 14 already formulates the shared constraint. §7.2 finds layer sensitivity uncorrelated with decay half-life. Its static frontier does not test the proposed transition schedule.

The remaining decision

Before generation, perturb each head’s forgetting and measure closing probability without answer labels. Choose target rates, compensate each width, then minimize old-content distortion by integer allocation. During generation lower KV first, switching state precision once at capacity.

Hybrid serving operators genuinely encounter premature budget exhaustion. Stochastic rounding already restores FP32 behavior at 16 bits. The first measurement should therefore compare sub-16-bit packed peak memory, cap hits, accuracy and effective decay against GGA+PW with progressive KV, including global decay doubling and exact-decay storage controls. Charge every residual, scale and transition buffer. Separate calibration gains from simply shortening reasoning.

On-file candidate classification (listing only unless opened above)

arXiv:2612.29580 | part | Closing probability, selective decay intervention and exact decay storage.
arXiv:2611.40077 | part | Shared hand-set decay intervention.
arXiv:2611.38968 | part | Joint budget, static uniform widths.
arXiv:2608.27513 | part | Decay-weighted precision selection.
arXiv:2610.39931 | part | Global discrete head allocation.
arXiv:2609.38169 | part | Propagated state error and precision allocation.
arXiv:2609.30950 | part | Readout-weighted retention distortion.
arXiv:2611.12127 | part | State rounding changes reasoning duration.
arXiv:2611.37751 | part | Termination-aware expert precision and knapsack.
arXiv:2610.15709 | part | Protects disappearing writes.
arXiv:2610.15139 | part | Quantized scale feedback and layer protection.
NeurIPS2026-LCFM-173810 | part | Same scale-feedback investigation.
NeurIPS2026:173810 | part | Same scale-feedback investigation.
arXiv:2611.01864 | part | Rounding-error accumulation and correction.
arXiv:2609.39185 | part | Suppresses accumulated rounding error.
arXiv:2610.29545 | part | Periodic state rounding.
arXiv:2608.30386 | part | Decay-based checkpoint compression.
arXiv:2612.12939 | part | Memory-length-adjusted pruning sensitivity.
arXiv:2611.07552 | part | Heterogeneous state ranks under fixed bytes.
arXiv:2612.28739 | part | Decay-informed rank selection.
arXiv:2610.36617 | part | Spectral state-rank allocation.
arXiv:2610.39418 | different | Preserves recurrence through basis rotation.
arXiv:2609.04490 | part | State writeback and error feedback.
arXiv:2505.18610 | part | Progressive KV precision reduction.
arXiv:2505.18610v2 | part | Revised progressive KV allocation.
arXiv:2603.08727 | part | Online KV demotion under a cap.
arXiv:2611.29497 | part | Capacity-triggered KV compression.
arXiv:2608.23599 | part | Irreversible page precision demotion.
arXiv:2609.02029 | part | Hybrid KV budgeting with native recurrence.
arXiv:2605.06675 | part | Rate-distortion bit allocation for KV.
arXiv:2610.18642 | part | Budgeted KV precision optimization.
arXiv:2609.07966 | different | Admission-time configuration selection.
arXiv:2611.35589 | part | Fisher-weighted discrete allocation for weights.
arXiv:2610.19934 | part | Recovers stopping after pruning.
arXiv:2612.11997 | part | Compression-induced nontermination.
arXiv:2609.04434 | different | Separates memory functions without allocating bits.
2026.findings-emnlp.2061 | different | Same memory-function study.
arXiv:2611.26153 | different | Migration scheduling rather than precision switching.

All five selected PDFs opened. Remaining classifications rely on supplied listings.
```