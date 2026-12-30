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
