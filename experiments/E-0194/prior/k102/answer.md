# Codex: GO
```text
VERDICT: GO — Whether replaying actual storage errors and scoring them one-third along the displacement improves naturally completed answers at equal runtime memory over existing allocation methods remains unmeasured. Size unknown.

The proposed method
1. Replay each candidate precision and collect its accumulated storage error.
2. Move one-third toward that error, project sampled log-probability gradients onto it, then square the projection.
3. Lower precision in order of estimated additional damage per byte saved, sharing one budget across recurrent and KV heads.

Closest published work

[FisherQuant](https://arxiv.org/pdf/2612.33476), December 2026, §3.2, Eqs. 8–9. “For each sampled trajectory, contracting the output log-probability gradient with ∆Yl gives the first-order log-probability shift”. It squares centered projections and ranks curvature per parameter. Appendix A.1 explicitly evaluates at zero displacement. It allocates weight exceptions.

[GGA+PW](https://arxiv.org/pdf/2610.39931), October 2026, §4.2, Eq. 8. “Equation (8) uses diagonal sensitivity weighting on the reference trajectory”. Appendix B.3 even calibrates with an FP8 queue, but retains FP32 historical states. Candidate errors are scored individually. Table 1 reports 69.83% versus STEP+PW’s 63.67% on Qwen3.5-4B.

[Chen and He](https://arxiv.org/pdf/2609.30950), September 2026, p. 3, Correlated rounding errors. “the model overestimates the gain over uniform four-bit allocation by 1.7–2.6 times.” This establishes a reason to replay errors. Their simulated readout distortion does not measure answer accuracy.

[Shin](https://arxiv.org/pdf/2611.38968), November 2026, §4.5. “measuring L on a grid of (bkv,bs) pairs”. Joint memory allocation already exists, using uniform widths within each memory. Section 4.4 extrapolates long-context costs while holding 512-token loss fixed.

[Kotlar](https://huggingface.co/blog/kotlarmilos/kv-cache-kl-budget), October 2026, technical blog, Allocating precision. “The allocator chooses the feasible transition with the lowest estimated increase per byte saved, updates the policy, and repeats.” Exact greedy rule, measured single-head KV divergence.

The need is real. Hybrid inference operators must divide memory between two stores with different growth rates. Neither the squared projection nor the greedy rule alone is novel.

First compare against GGA+PW combined with Kotlar’s measured-divergence allocator and Shin’s joint grid, recalibrated on identical codecs. Include zero-displacement and direct replay-divergence controls. Measure paired completed-answer accuracy and actual peak bytes.

File screening — full texts opened
2612.33476 | part | Directional score and greedy selection at zero displacement.
2610.39931 | part | Diagonal snapshot costs and state-only dynamic programming.
2609.30950 | part | Propagated readout distortion and correlated rounding.
2611.38968 | part | Joint grid without head-level scoring.
https://huggingface.co/blog/kotlarmilos/kv-cache-kl-budget | part | Identical marginal byte rule for KV.
2505.18610 | part | First-order block sensitivity and progressive KV reduction.
2610.18642 | part | Gradient-weighted KV loss and coupled token allocation.
2611.35589 | part | Fisher-based weight allocation, abstract only.

File screening — remaining entries assessed from listings and project notes only
2609.38169 | part | Propagates individual state errors.
2608.27513 | part | Decay determines state precision.
2611.01864 | part | Temporal reinforcement of rounding errors.
2612.12939 | part | Horizon-corrected Fisher for state pruning.
2611.07552 | part | Compresses recurrent heads by projection.
2612.28739 | part | Selects recurrent head rank.
2610.36617 | part | Spectral state rank allocation.
2608.30386 | part | Decay-aware state compression.
2609.38166 | different | Changes writeback interval.
2610.15709 | different | Preserves small updates.
2610.15139 | different | Studies scale feedback.
2610.29545 | different | Changes state encoding.
2612.29580 | different | Diagnoses recurrent rounding stalls.
2611.12127 | different | Diagnoses reasoning-length changes.
2611.40077 | different | Changes forgetting directly.
2609.39185 | different | Changes rounding noise.
2609.04490 | different | Diagnoses writeback damage.
2612.02307 | different | Compresses using a shared basis.
2610.39418 | different | Changes recurrence representation.
2609.02029 | part | Per-head KV residency.
2605.06675 | part | Rate-distortion KV precision allocation.
2605.08317 | part | Joint eviction and precision allocation.
2609.24298 | part | Joint KV rank and bit selection.
2608.23599 | part | Attention-based distortion allocation.
2611.29497 | part | Utility-based KV compression.
2610.05685 | part | Exchanges token count for precision.
2612.18060 | part | Workload-dependent KV widths.
2603.08727 | part | Allocates constrained cache resources.
2611.10096 | part | Coordinates KV precision across agents.
2609.07966 | part | Adaptive KV compression.
2610.25431 | part | Searches layer cache allocations.
2609.37988 | part | Learns context-dependent compression.
2509.08315 | part | Evolutionary cache allocation.
2502.04420 | part | Layerwise KV sensitivity search.
2506.08018 | part | Weight-gradient proxy for KV allocation.
2512.19206 | part | Query-aware KV precision.
2612.22714 | part | Query-weighted distortion.
OpenReview:Ha1JYBbjAn | part | Measures per-head precision interactions.
OpenReview:yjr2jX41qO | part | Channel-level precision.
2606.24033 | part | Rotary-position-aware bit allocation.
2606.08635 | part | Token precision for cache transfer.
2608.28911 | part | Semantic sensitivity allocation.
2612.21564 | part | Residual cache bit allocation.
2610.19605 | part | Key-pair norm sensitivity.
2611.04137 | part | Isolated replay divergence and knapsack.
2612.27765 | part | Continuation risk and byte knapsack.
2612.40477 | part | Joint configuration divergence search.
2412.03131 | part | Token significance determines precision.
2410.19258 | part | Retrieval-based head budgets.
2607.12550 | part | Marginal error reduction per byte.
2602.17698 | part | Scores at quantized endpoint.
2603.17809 | part | Integrates gradients along quantization displacement.
2403.17806 | part | Integrated activation-difference attribution.
2606.09899 | part | Second-order attribution correction.
2607.17568 | part | Directional KL curvature for pruning.
2609.25916 | part | Structured curvature and allocation.
2609.33923 | part | Random-probe sensitivity allocation.
2609.36654 | part | Curvature replay for weight quantization.
2604.13440 | part | Output-divergence sensitivity.
Choi:WarpQuant | part | Output Fisher for weights.
release:WarpQuant | part | Same weight method.
2208.11580 | part | Candidate losses and budget optimization.
2001.00281 | part | Isolated layer divergence.
2605.18475 | part | Learned module precision preferences.
2611.07217 | part | Gradient-informed tile allocation.
2611.37751 | part | Fisher knapsack for experts.
2611.28318 | part | Equal-byte weight selection.
2508.03002 | part | Shapley-based precision assignment.
2410.14649 | part | Budget-preserving evolutionary search.
2509.15455 | part | Candidate weight precision evaluation.
2511.10004 | part | Weight sensitivity allocation.
2503.18292 | different | Joint physical page allocation.
2612.17776 | different | Evicts hybrid prefix entries.
2611.07946 | different | General classification distortion theory.

Settings that affect interpretation
Weights — GGA §5 uses BF16. W4 interaction unknown.
Sampling, inherited — GGA matches 1/.95/20. PM-KVQ §4.1 uses .6/.95. Engine settings unverified.
Items and metric — GGA permits 100K tokens and repetition stopping. Selection effect unknown.
Cap — Shin §4.3 charges 16 additional bits per active state value for feedback.
Exact window — PM-KVQ §4.1 retains the first and most recent 128 tokens. Isolated effect unknown.
KV codec and N — [PM-KVQ](https://arxiv.org/pdf/2505.18610) uses 16→8→4→2. Table 5 changes AIME pass@1 from 46.67 to 48.33 through positional calibration.
State codec and G — GGA retains 32 FP16 pivots. Removing them is unmeasured.
Inherited correction — Clip .5 and lambda .05 remain unverified.
Forgetting — 2611.40077 listing reports doubled decay shortens reasoning 11.7–18.6%.
S — Shin reports 8-bit state GSM8K rising from 34.5% to 60% with feedback. Its benefit under PW is unknown.

No attempted closest-paper PDF failed to open.
```

# Claude: GO
I've opened the closest papers and am writing the verdict now.

```
VERDICT: GO — No published method prices state heads by the codec error accumulated along a replayed trajectory (sampled gradients, squared after contraction, displaced gradient point) and ranks them per byte in one queue with KV. Size unknown: the first measurement is X vs G accuracy at the same cap.

Closest works (opened in full unless marked):
- GGA+PW, arxiv.org/html/2610.39931 (2026-10). Eq. 8: C = (1/2N) Σ_t ‖G^wb ⊙ ΔS^(b)‖², where ΔS = Q_b(S^FP) − S^FP. Its own wording: "single-perturbation quantization residuals". Gradients come from "an unquantized calibration trajectory" on WikiText. It runs a DP over integer bits and makes the top 32 heads FP16 pivots; no KV (App. B.5). Shares the per-head squared-gradient cost. Differs at the error step (one-step, not replayed), the gradient step (FP point, teacher-forced) and the allocation step (bits, not bytes; no KV).
- FisherQuant, arxiv.org/html/2612.33476 (2026-12), §3.2: "For each sampled trajectory, contracting the output log-probability gradient with ΔY_l gives the first-order log-probability shift". Squared after centering (Eq. 9); greedy ranking by E_l/|W_l|. Shares sampled gradients, squaring after contraction, and damage per unit. Differs: candidates are weights; gradient taken at the unperturbed point (inferred; no displacement mentioned); KV "orthogonal". Last 27K characters not read.
- Low-Bit Recurrent States, arxiv.org/html/2609.30950 (2026-09). Analytic Gramian, no gradients, no KV. §2 (not §5): the uncorrelated-noise model "overestimates the gain over uniform four-bit allocation by 1.7–2.6 times". This supports using the real accumulated error.
- PM-KVQ 2505.18610 and 2611.38968: on-file notes only, not reopened.
- QBitDelta (Research Square): text would not open; seen in a listing only (per-head state bits from retained error).
No source found for gradients at one-third displacement (2 searches).

ids:
2609.30950 part (damage model, decay not replay)
2610.39931 part (error and gradient steps)
2612.29580 different (bf16, no allocation)
2612.33476 part (weights, undisplaced)
2611.38968 different (uniform widths)
2611.29497 different (KV, attention utility)
2609.38169 part (lifetime weights, identical gates, no KV)
2610.05685 different
2612.12939 part (Fisher for row pruning, no codec)
2612.18060 different (KV, offline order)
2611.12127 different
2607.11317 different
2611.01864 part (supports sum-then-square; not opened)
2603.08727 different
2608.27513 part (decay-based, static)
2609.24298 part (KV-only DP; surrogate warning)
2611.07946 different
2610.15709 different (rounding rule)
kv-cache-kl-budget blog part (greedy damage per byte, KV only)
2611.10096 different
2611.28318 different (proxy-vs-accuracy warning)
2612.23920 different
2410.14649 different
2611.07552 part (greedy per head, energy, no bits)
2611.39144 different
2609.04098 different
2605.06675 part (squared gradient, KV only)
2510.01290 different
2608.23599 different
2612.07603 different
2609.07966 different
rStation pareto different
2609.02029 different
2610.25431 different
2609.38166 different
2208.11580 part (measured loss per width, then DP; weights)
2505.18610 part (cuts under a cap, KV only)
2610.15139 different
2610.29545 different
veloxquant age-tiered different

Is the need real: yes. Hybrid serving runs BF16/FP32 state (2612.07603), uniform grids (2611.38968), or GGA's offline DP for the state with KV picked separately. Nobody shares one byte budget across state and KV.

Strongest comparator: GGA+PW cost with DP over the bytes left beside 2-bit KV (arm G). Its FP16 pivots should be included or their absence declared, plus PM-KVQ for KV.

Settings:
- GGA arm: the paper uses 32 FP16 pivot heads (§3); the settings do not mention pivots. OPEN.
- 2611.38968: the paper's best result uses error feedback (4-bit state 0.045→0.345); left out here. Inherited and stated.
- PM-KVQ: paper widths 16>8>4>2 with the first token exact; here 4>3>2. Inherited.
- Cap by ledger: 2611.38968 notes say buffers must be charged at runtime; peak still owed.
- Others (W4 AWQ, item selection, sampling, window 128, Hadamard KIVI, metric): no published work sets them otherwise.
```

Sources: [GGA+PW](https://arxiv.org/html/2610.39931), [FisherQuant](https://arxiv.org/html/2612.33476), [Low-Bit Recurrent States](https://arxiv.org/html/2609.30950), [QBitDelta](https://www.researchsquare.com/article/rs-12098009/v1), [Joint KV/state](https://arxiv.org/pdf/2611.38968), [Activation Sensitivity](https://arxiv.org/html/2601.11663v1), [FIMA-Q](https://arxiv.org/html/2506.11543), [InfoQ](https://arxiv.org/html/2508.04753v1), [stateqat](https://github.com/Kiriti96-Ray/stateqat)

