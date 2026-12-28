# Codex: GO
```text
VERDICT: GO — Whether signed correctness gradients improve naturally completed answers over unsigned allocation at equal measured hybrid-cache bytes remains unmeasured, size unknown.

Steps
1. Sample calibration trajectories and grade their outcomes.
2. Estimate each head’s signed accuracy change from the covariance of correctness and trajectory log-probability perturbation.
3. Immediately accept beneficial cuts.
4. Rank remaining state and KV cuts together by predicted loss per byte until feasible.

Closest full texts

RLKV, May 2026, https://arxiv.org/pdf/2510.08525
§3.2, Eq. 3 — “the advantage Ai is positive for outputs leading to correct reasoning and negative for incorrect reasoning.” Shares outcome-weighted policy gradients. Learns sparse full-history gates instead of pricing individual quantization errors.

GGA+PW, October 2026, https://arxiv.org/pdf/2610.39931
§4.2 — “Both stages are solved by global dynamic programming”. Squared adjoints and residuals remove direction. Table 1 gives 69.83 versus 63.67 for STEP+PW on 4B.

Joint quantization, November 2026, https://arxiv.org/pdf/2611.38968
§2 — “use uniform group quantization within each memory and leave the composition with intra-memory schemes to future work.” Shares the joint budget.

RateQuant, May 2026, https://arxiv.org/pdf/2605.06675
Algorithm 1 — “maintain a max-heap sorted by marginal gain”. Shares greedy head allocation using unsigned KV distortion.

MultiAlloc, October 2026, https://arxiv.org/pdf/2610.18642
Appendix, p.13 — “measure the magnitude of first-order perturbations with the following non-negative surrogate”. Table 1 beats PM-KVQ 46.35–44.95 at 423 MB.

Need and comparison

Hybrid reasoning deployment has a real allocation problem. Joint quantization reports 3% GSM8K accuracy at KV2/state8. Compare against a calibrated sweep of joint splits with GGA+PW and RateQuant or MultiAlloc inside each split. Include identical-codec unsigned and sign-shuffled controls. First measure held-out single-cut sign prediction and joint-plan accuracy at matched packed peak. The covariance identity alone is standard policy-gradient theory.

Settings

Weights — GGA and PM-KVQ use BF16. AWQ interaction unknown.
Items — GGA uses frozen random problems, 2–5 responses. Completion-selection bias unknown.
Sampling inherited — GGA matches 1/.95/20. Engine unverified.
Cap — GGA Table 7 charges 5.784 bits/value for @4+PW.
Window — PM-KVQ protects first and recent 128, effect unisolated.
KV codec — PM-KVQ Table 4 gives 38.33 versus 12.08 AIME for equivalent versus direct shrinking.
State — GGA retains 32 FP16 heads, groups 32, FP8 PW8. Inherited clip/lambda unverified.
Forgetting — https://arxiv.org/pdf/2611.40077 Table 3, κ=2 shortens thinking 11.7–18.6%.
N — https://arxiv.org/pdf/2505.18610 Table 5, positional scaling ×4 adds 1.66 points.
G — fixed KV2 risks collapse above.
S — joint paper p.9, feedback raises KV4/S6 .100→.555, costing 16 extra state bits.
Metric — GGA allows 100K outputs and detects repetition. Cap effect unknown.

IDs (remaining entries assessed from supplied listings only)

rStation:kv_cache_pareto_frontier/1 | part | question-selected page upgrades
arXiv:2505.18610v2 | part | unsigned block Taylor sensitivity
arXiv:2609.02029 | part | per-head history windows
arXiv:2609.07966 | part | admission-time correctness prediction
arXiv:2612.28739 | part | energy-selected state ranks
arXiv:2609.24298 | part | joint KV rank and bits
arXiv:2611.07552 | part | state covariance ranks
arXiv:2610.19605 | part | norm-selected key precision
arXiv:2611.28318 | part | equal-byte NLL search
arXiv:2510.10964 | part | reasoning memory frontier
OpenReview:34VlQmtqkM | part | composed answer margins
OpenReview:b6qQmQ2F13 | part | reasoning memory frontier
NeurIPS2026:flips-not-random | part | beneficial versus harmful flips
arXiv:2509.08315 | part | evolutionary cache allocation
arXiv:2611.35589 | part | unsigned Fisher knapsack
arXiv:2603.08727 | part | token demotion and eviction
arXiv:2612.21564 | part | residual KV allocation by KL
arXiv:2512.01953 | part | system-level memory frontier
NeurIPS2026-156960 | part | first-order decision flips
arXiv:2510.08525 | part | rollout reward head gates
arXiv:2612.29580 | part | selective recurrent precision
arXiv:2611.38968 | part | uniform joint split
arXiv:2611.29497 | part | competing token compression utilities
arXiv:2610.25431 | part | task-score allocation search
arXiv:2609.25916 | part | curvature-based allocation
OpenReview:Ha1JYBbjAn | part | teacher-forced head precision, PDF browser challenge
arXiv:2605.18475 | part | reconstruction-based weight allocation
arXiv:2609.37988 | part | learned KV precision and depth
arXiv:2606.19558 | part | accuracy direction diagnostic
HF:Jakevin/kev-d3-paper-v9.1 | part | byte-priced weight sensitivity
arXiv:2608.06564 | part | decision-margin perturbations
arXiv:2611.07217 | part | gradient-selected tiles
arXiv:2606.03928 | part | stochastic KV eviction
arXiv:2510.01290 | part | thought-dependent precision
arXiv:2502.04420 | part | layer KV precision search
arXiv:2607.23047 | part | upstream-conditioned sensitivity
ACL:2026.findings-acl.1314 | part | asymmetric K/V precision
arXiv:2608.28911 | part | semantic KV precision
NeurIPS2026-151104 | part | signed flip diagnosis
arXiv:2605.08317 | part | distortion-based eviction and bits
arXiv:2610.36617 | part | state spectral rank allocation
arXiv:2610.06479 | part | future-logit KL eviction
2026.findings-acl.201 | part | hybrid KV eviction and precision
arXiv:2410.14649 | part | budget-preserving search
arXiv:2511.06516 | part | task-conditioned weight allocation
arXiv:2609.38169 | part | state readout Gramian
OpenReview:yjr2jX41qO | part | channel precision
arXiv:2610.39931 | part | unsigned state-head DP
arXiv:2611.10096 | part | coordinated KV precision
arXiv:2612.22714 | part | query-weighted score error
arXiv:2505.18610 | part | block sensitivity
arXiv:2609.30950 | part | recurrent Gramian distortion
arXiv:2611.37751 | part | termination-sensitive expert precision
arXiv:2608.30564 | part | hierarchical weight allocation
arXiv:2608.27513 | part | decay-selected state precision
arXiv:2606.24033 | part | separable key distortion
arXiv:2506.08018 | part | gradient-ranked KV layers
arXiv:2611.40077 | different | decay intervention
arXiv:2611.26322 | part | signed adjoint residual
arXiv:1811.08886 | part | reward-driven weight policy
byteshape-2026-07 | part | correct versus incorrect flips
arXiv:2610.18642 | part | explicitly unsigned perturbation
arXiv:2504.07389 | part | task-circuit weight precision
arXiv:2605.06675 | part | greedy KV marginal gains
arXiv:2512.19206 | part | query-selected KV precision
arXiv:2612.14202 | different | policy execution backend
arXiv:2607.00686 | part | goal-oriented signed refinement
arXiv:2606.09899 | part | intervention gradient approximation
```

# Claude: GO
```
VERDICT: GO — no published allocator uses a signed, outcome-based value for each head to choose bits for recurrent state and KV under a runtime cap; how much accuracy that adds over GGA+PW at equal peak is unmeasured. The first measurement: does the signed per-head estimate predict measured accuracy changes better than item noise (200 items × 2 seeds)?

Closest works (full text opened unless marked):
- GGA+PW, arXiv 2610.39931 (2026-10), §4.2.2 Eq. 8: cost is "squared candidate quantization residuals coordinatewise [weighted] with squared gradients", on 32×2048 WikiText-2, DP knapsack. Shares heads, state and DP. Differs at the value step: never negative, loss not outcome, fixed text not own samples, no KV.
- PM-KVQ, arXiv 2505.18610v2 (2026-07), §3.2 Eq. 5: s = ‖G_K⊙(K−Q_b(K))‖₁ + …, integer program over blocks, RedPajama calibration. Same steps for KV blocks; L1 norm so never negative; no state.
- RateQuant, arXiv 2605.06675 (2026-05), §3.2/Alg. 1: squared gradient per head, greedy marginal gain. Table 3: wrong distortion model takes KIVI 2.5 b PPL 49→87. Differs at sign and outcome.
- 2611.38968 (2026-11), §4.5: "measuring ℒ on a grid of (b_kv, b_s)", one width per memory; §2 leaves mixed precision "to future work". Differs at the head step.
- RLKV, arXiv 2510.08525 (2025-10; seen in listing only): picks heads from rollout correctness rewards, but full vs local attention, trained gates, no bits.
No paper found that uses Cov(correct, Δlog p) on self-generated text to rank compression units (3 searches, 1 extended).

Ids from files:
2610.39931 part (value step: never negative, loss-based) | 2505.18610v2/2505.18610 part (never negative, KV only) | 2611.38968 different (no per-head) | 2510.08525 part (outcome signal, eviction not bits) | OpenReview:34VlQmtqkM part (predicts accuracy from block margins, labelled items, MMLU) | NeurIPS2026:flips-not-random part (W→R ≈ R→W flips, so signed effects exist; no allocation) | NeurIPS2026-156960 part (first-order flip theory under-predicts 3.5–454×: a risk for this method) | 2611.35589, 2611.37751, 2506.08018, 2609.24298 different (Fisher/KL, never negative) | 2611.28318 part (NLL gain → accuracy loss: why outcome beats loss) | 2609.02029, 2612.29580 different | 2611.26322, 2607.00686 part (signed first-order goal errors, PDE only)

Need is real: PM-KVQ, GGA and RateQuant all minimise a non-negative proxy. 2611.28318 shows such a proxy can lower NLL while accuracy drops (ARC-C 156 vs 163/400). Today people use GGA's DP, or uniform widths.

Strongest comparison: GGA+PW cost with DP at equal bytes (arm G), plus a squared-gradient greedy (RateQuant) with KV in the same queue.

Settings:
- Error feedback (2611.38968): 6-bit state GSM8K .105→.560 with it. Left out of S, so S is weakened; inherited from the user.
- Calibration text: GGA WikiText-2 32×2048, PM-KVQ RedPajama 512×2048 with positional interpolation (×4). Ours uses the model's own texts in X only, so the comparison mixes signal and data.
- KV distortion model: RateQuant shows a mismatch can flip the allocation; KIVI+Hadamard cost per head should be fitted, not carried over.
- Exact sink token: KVSink 2508.04257 (on-file note) cuts key error by up to 81%; PM-KVQ keeps the first token exact; ours does not.
- PM-KVQ widths: paper 16>8>4>2 vs ours 4>3>2 (inherited from the user).
- Cap-hit metric: sglang#51531 (on-file note), bf16 state takes cut-offs 285→370 per 1,000, so natural end matters.
Sampling, clip/λ and kappa-2 forgetting: inherited and OPEN; no published value checked.
Not opened: 2610.39931 last 21K chars; RateQuant past 100K chars; OpenReview:34VlQmtqkM, flips-not-random and 156960 from on-file notes only.
```

Sources: [2610.39931](https://arxiv.org/html/2610.39931) · [PM-KVQ](https://arxiv.org/html/2505.18610v2) · [RateQuant](https://arxiv.org/html/2605.06675v2) · [2611.38968](https://arxiv.org/html/2611.38968) · [RLKV](https://arxiv.org/html/2510.08525v2)

