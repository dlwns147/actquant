```text
VERDICT: GO
Whether replaying accumulated codec errors improves the allocation of bytes between recurrent heads and KV, measured by correct naturally terminated answers at equal peak memory, remains open. Size unknown.

What is already published

[Fish­erQuant](https://arxiv.org/pdf/2612.33476), December 2026, §3.2, Eqs. 8–9. “For each sampled trajectory, contracting the output log-probability gradient with ∆Yl gives the first-order log-probability shift”. It squares after contraction, centers within prompts and greedily ranks curvature per parameter. This substantially anticipates the proposed score and allocation rule. Its candidates are weight projections.

[GGA+PW](https://arxiv.org/pdf/2610.39931), October 2026, §4.2.2. “Equation (8) uses diagonal sensitivity weighting on the reference trajectory”. It allocates recurrent heads using individual writeback errors. It misses accumulated codec errors and signed interactions.

[STEPQuant](https://arxiv.org/pdf/2609.38169), September 2026, Appendix B, p.18. “The lifetime weight Lu is applied to the candidate-format distortion after that distortion is averaged over state samples.” It models persistence rather than replaying each candidate.

[Joint KV and state quantization](https://arxiv.org/pdf/2611.38968), November 2026, §4, p.6. “measuring L on a grid of (bkv,bs) pairs and reading off the Pareto frontier”. It already decides between stores, using uniform widths.

[PM-KVQ](https://arxiv.org/pdf/2505.18610v2), July 2026 revision, Eq. 5. “si,b = ∥GKi ⊙ (Ki − Qb(Ki))∥1 + ∥GVi ⊙ (Vi − Qb(Vi))∥1”. Absolute contributions lose cancellation. Only KV competes for bytes.

The need is real

Hybrid-model operators already face this choice. Joint quantization, p.9, reports 99.5% budget exhaustion with six-bit state versus 48.5% with BF16. GGA Table 1 improves Qwen3.5-4B seven-task accuracy from 63.67% to 69.83% with the same PW window. Neither measures the proposed gain.

Strongest comparison

Sweep the memory split between GGA+PW and PM-KVQ, selecting on separate calibration data. Also adapt FisherQuant’s score to single-step versus replayed errors. Hold rotations and candidate formats constant. Measure packed peak bytes and paired completion accuracy on fresh items, including original nonfinishers.

Settings

Weights — GGA §5.1 uses BF16. W4 transfer unknown.
Items — GGA uses fixed random task samples. Selection effect unknown.
Sampling — GGA matches 1/.95/20. Inherited engine settings unverified.
Cap and metric — GGA permits 100K output tokens and detects repetition. Shorter-cap effect unknown.
Exact window — PM-KVQ protects the first token. Isolated effect unknown.
KV and PM-KVQ — Original 16/8/4/2. Table 5 positional interpolation gains 1.66 points.
State and GGA — GGA retains 32 FP16 heads. Table 7 shows PW gains 2.60 points at similar storage. Inherited correction constants unverified.
Joint grid — Feedback raises KV4/S6 accuracy from .100 to .555. Charge its residual.
Forgetting — 2611.40077 reports 11.7–18.6% shorter reasoning, listing only.

File IDs, with listing-only evidence marked *

2610.39931 | part | diagonal state allocation
2609.38169 | part | lifetime-weighted reconstruction
2611.38968 | part | uniform joint grid
2505.18610v2 | part | absolute KV sensitivity
2505.18610 | part | same KV method, earlier version *
2608.27513 | part | decay-based channel allocation
2609.30950 | part | modeled accumulated readout distortion
2611.35589 | part | Fisher-weighted weight allocation
2609.24298 | part | rotated KV bit and rank allocation *
2611.07552 | part | recurrent basis and head ranks *
2610.15139 | part | recursive scale feedback *
NeurIPS2026:173810 | part | same scale feedback *
NeurIPS2026-LCFM-173810 | part | same scale feedback *
2611.01864 | part | correlated rounding errors *
2612.29580 | part | selective head protection *
2609.02029 | part | head residency budget *
2510.08525 | part | learned KV head selection *
OpenReview:34VlQmtqkM | different | predicts compressed accuracy *
OpenReview:b47jrUdTcU | different | KV compression only *
2612.28739 | part | recurrent rank compression *
2610.39418 | part | recurrent basis rotation *
2610.36617 | part | spectral rank allocation *
2612.02307 | part | shared recurrent basis *
2608.30386 | part | decay-aware state compression *
2612.12939 | part | memory-dependent pruning *
2602.04852 | part | state dimension reduction *
2611.14246 | different | online state decomposition *
2610.15709 | different | protects writes *
2610.29545 | different | changes rounding schedule *
2609.39185 | different | changes error correlation *
2609.04490 | part | recurrent writeback feedback *
2611.36893 | different | checkpoint compression *
2611.40077 | different | changes forgetting *
2609.04098 | different | quantizes projections *
2610.18139 | different | error compensation *
Choi:WarpQuant | part | diagonal Fisher per byte *
release:WarpQuant | part | same weight method *
2607.17568 | part | Fisher interactions across removals *
2609.25916 | part | directional curvature allocation *
2604.13440 | part | output KL sensitivity *
2607.00686 | part | adjoint-weighted accumulated residual *
OpenReview:aqq2yGKhmU | part | directional downstream error *
2610.18642 | part | gradient-weighted KV allocation *
2506.08018 | part | gradient-based KV widths *
2502.04420 | part | layer sensitivity search *
2605.06675 | part | separable KV rate allocation *
2605.08317 | part | joint KV eviction and precision *
2605.03562 | part | query-weighted KV distortion, withdrawn *
2610.06479 | part | future-logit KL eviction *
2612.22714 | part | query-weighted key widths *
2606.24033 | part | position-aware KV widths *
2608.23599 | part | graded KV allocation *
OpenReview:Ha1JYBbjAn | part | head interactions and scale timing *
OpenReview:yjr2jX41qO | part | channel-level KV allocation *
2512.19206 | part | query-aware KV precision *
2610.19605 | part | key-cache precision *
2612.21564 | part | residual KV bit allocation *
2612.14202 | different | KV execution framework *
2605.18475 | part | global weight budget *
2611.07217 | part | gradient-informed weight allocation *
2611.28318 | part | equal-byte search *
2609.33923 | part | probe-based precision allocation *
1807.08305 | part | task-dependent projection and quantization *

All five principal full texts opened.
```