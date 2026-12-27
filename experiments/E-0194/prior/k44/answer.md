# Codex: GO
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

# Claude: STOP
```
VERDICT: STOP
Every memory-allocation step is already published: decay-weighted per-head state widths, holding decay steady at low state widths with a per-head scale, joint KV/state budgets with KV lowered first, and decay edits that end thinking sooner. What is left is the per-head decay choice. That changes the model's behaviour; it does not allocate memory, and it has to beat a gap of 1.3 points: GGA@44+PW-S8 scores 78.63% against FP32 79.95% on Qwen3.5-9B (arXiv:2610.39931 §5.2).

Closest works (full HTML opened unless marked):
- arXiv:2611.40077 (2026-11), Forget Faster, Think Shorter. §3: "For every recurrent head in every recurrent layer we set" one κ. With κ=2, thinking is 12–19% shorter on MATH-500, and 2B MATH-Dev rises 66.5→76.0 (in-sample). The paper quantizes nothing ("we keep the state in float32"). Shared: decay rate → thinking length. Differs at the per-head choice from end-of-thinking probability, which §5 lists only as future work ("edits restricted to some layers").
- arXiv:2612.29580 (2026-12), Cannot Forget, Cannot Stop. §4.3: "On Gated DeltaNet, lost decay drives the damage." Keeping the slowest 10% of heads in fp32 removes most of the extra budget hits. In §3.3 an fp32 scale absorbs decay at each step. §5 cites Li et al. 2026 keeping "per-head decay in a single fp32 scalar between merges of a 4-bit state". Shared: decay held by per-head constants, including at 4 bits. Differs at the decay target, which stays the native one.
- arXiv:2610.39931 (2026-10), GGA+PW. Per-head widths {2,4,6,8} are chosen "by global dynamic programming" under an integer-sum budget, with forgetting carried in the adjoint (§4.2). Shared: integer allocation of state widths. Differs in its objective (gradient-weighted loss, not loss of old content) and has no KV.
- arXiv:2611.38968 (2026-11), Joint KV/state quantization. §8: "bits should be removed from the KV cache first and the state should keep its bits"; §1: "The two memories can be allocated almost independently." Shared: KV first under one cap. Differs in using uniform widths and no schedule during decoding.
- arXiv:2609.30950 (2026-09), Gramian. §2–3: per-head widths from decay-based observability Gramian weights. Shared: retention-weighted integer widths. Differs: no generation endpoint, no KV.
- Seen only in a listing: QBitDelta (Research Square rs-12098009: "scalar decay alone reproduces >96% of bit choices"). Abstract only: DAMP (arXiv:2608.27513).

Ids from the files:
2611.40077 part (head choice) | 2612.29580 part (decay target) | 2611.12127 part (16-bit only) | 2608.27513 part (FP16/INT8, no KV) | 2609.30950 part (objective) | 2611.38968 part (uniform widths) | 2610.15139 / NeurIPS2026-LCFM-173810 different (scale feedback) | 2609.39185 different | 2610.15709 part (lost updates, no allocation) | 2611.01864 different | 2608.30386 part (static decay horizon) | 2609.04098 different | github:Jeevash23 part (imposed decay, no quantization) | 2611.37751 part (</think>-aware knapsack, weights) | 2612.12635 different | 2611.35589 / 2607.00908 part (knapsack/ILP over weights) | 2611.07552 / 2612.28739 part (state rank, not width) | 2609.02029 / 2610.19605 / 2505.18610 different (KV only) | 2612.07603 different | 2606.15007 / 2604.12374 different (SR at 16 bits)

Is the need real: yes. vLLM stores state in bf16 by default, and that already costs up to 9.2 points (2612.29580). SGLang fixes or elastically splits its Mamba and KV pools by heuristic. Today people keep the state in fp32 or use GGA+PW, and quantize KV.

Strongest baseline a plan must beat: GGA+PW-S8 state widths with the decay-absorbing scale, KV lowered first per 2611.38968, plus uniform κ=2. Unmeasured: per-head vs uniform κ on top of that stack at 4B.
```

Sources: [2611.40077](https://arxiv.org/html/2611.40077v1), [2612.29580](https://arxiv.org/html/2612.29580v1), [2610.39931](https://arxiv.org/html/2610.39931v1), [2611.38968](https://arxiv.org/html/2611.38968v1), [2609.30950](https://arxiv.org/html/2609.30950v1), [2608.27513](https://arxiv.org/abs/2608.27513), [QBitDelta](https://www.researchsquare.com/article/rs-12098009/v1), [PyTorch/SGLang blog](https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/)

