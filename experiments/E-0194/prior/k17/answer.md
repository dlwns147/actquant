# Codex: GO
```text
VERDICT: GO — Whether separating beneficial forgetting from harmful write noise improves allocation over GGA+PW at identical runtime bytes remains unmeasured; size unknown.

The proposed decision
1. Sample continuations from the unquantized model.
2. For each head and width, run the live codec and separate systematic decay/write attenuation from residual error.
3. Backpropagate future log-likelihood to each post-write state. Price residual noise by Σₜ⟨gₜ,rₜ⟩².
4. Measure the systematic intervention’s benefit separately and maximize benefit minus noise cost under the byte cap.

Closest works — full texts opened

• GGA+PW (2026-10) https://arxiv.org/pdf/2610.39931
§4.2, Eq. 8: “Equation (8) uses diagonal sensitivity weighting on the reference trajectory”. Already computes the future-only writeback adjoint and optimizes head widths. WikiText-2 calibration, isolated residuals and Σᵢgᵢ²rᵢ² omit within-write directional interactions and the signed mean benefit.

• STEPQuant (2026-09) https://arxiv.org/pdf/2609.38169
§3.2: “Lifetime-aware Bit Allocation assigns higher precision to units with larger quantization errors and longer memory lifetimes.” Appendix A derives propagated readout error. Allocation uses lifetime-weighted distortion.

• Cannot Forget, Cannot Stop (2026-12) https://arxiv.org/pdf/2612.29580
Table 1: “Slowest 10% 77 +2.6 −3.0 88 [77, 99]”. Selective FP32 removes 88% of excess bf16 budget hits on Qwen3.5-9B. Separates stalled decay and writes experimentally, without pricing residual noise.

• Forget Faster, Think Shorter (2026-11) https://arxiv.org/pdf/2611.40077
Appendix Table 3: “Qwen3.5-4B 94.8→96.4 +1.6 [−0.4, 3.6] −17.2 [−20.9, −13.5]”. Doubling decay shortens thinking on MATH-500. The intervention is global and independent of quantization.

• Quantizing Recurrent Language Models Is Easier Than You Think (2026-11) https://arxiv.org/pdf/2611.01864
Appendix C, Proposition 3 proof: “Thus positive cross terms can occur over arbitrarily many successive steps, even with strict decay.” Test whether centering actually removes temporal covariance before trusting step 3.

Need and benchmark

Hybrid-model serving already faces concurrent-request state memory pressure. STEPQuant implements compressed updates in SGLang. GGA Appendix Tables 7–8 report Qwen3.5-4B GGA+PW at 5.784 bits/value scoring 69.83 versus STEP+PW’s 63.67 at 5.790. Mean output remains 29.07K versus FP32’s 24.94K tokens. This is measurable remaining overhead, with unknown recoverable fraction.

Compare against GGA+PW using identical codecs, queues, pivots and measured peak bytes. First measure held-out accuracy and generation length for equal-byte head swaps, ablating centering, directional scoring and forgetting credit separately.

Candidate IDs — all entries below except the five linked above are listing-only. No selected full text failed to open.

arXiv:2610.39931 | part | Future adjoint and global widths, diagonal uncentered cost.
arXiv:2609.38169 | part | Lifetime-weighted head allocation.
arXiv:2612.29580 | part | Separates decay/write stalls and protects slow heads.
arXiv:2611.40077 | part | Measures benefit of accelerated forgetting.
arXiv:2611.01864 | part | Repeated rounding covariance and reinforcement.
arXiv:2608.27513 | part | Decay-based mixed state precision.
arXiv:2609.30950 | part | Future readout Gramian replaces likelihood sensitivity.
arXiv:2612.12939 | part | Memory-corrected Fisher for state pruning.
arXiv:2611.12127 | part | Measures recurrent rounding damage and stochastic recovery.
arXiv:2610.15709 | part | Detects and preserves weak writes.
arXiv:2609.39185 | part | Controls accumulated rounding noise using dither.
arXiv:2610.15139 | part | Live scale feedback and state distortion.
NeurIPS2026-LCFM-173810 | part | Tests learned layer allocation against uniform storage.
NeurIPS2026:173810 | part | Same scale-feedback allocation comparison.
arXiv:2611.38968 | part | Joint cache/state quantization with error feedback.
arXiv:2609.04490 | part | Lost writeback updates and feedback recovery.
arXiv:2609.38166 | different | Buffers recent writes to change rounding frequency.
arXiv:2610.29545 | different | Periodic encoding changes the codec.
arXiv:2610.39418 | different | Rotates recurrent coordinates before quantization.
arXiv:2611.07552 | part | Allocates state rank by head covariance.
arXiv:2612.28739 | part | Chooses head ranks by retained singular energy.
arXiv:2610.36617 | part | Allocates spectral rank using balanced state subspaces.
arXiv:2608.30386 | part | Uses decay horizon for checkpoint compression.
arXiv:2602.04852 | part | Gradient-based state pruning comparator.
arXiv:2611.35589 | part | Fisher trace times measured weight error and knapsack.
arXiv:2609.25916 | part | Direction-sensitive curvature and budgeted allocation.
arXiv:2607.17568 | part | Fisher Gram interactions across pruning interventions.
arXiv:2611.07217 | part | Gradient-informed precision protection by tile.
arXiv:2611.37751 | part | Fisher allocation with termination-sensitive expert protection.
Choi:WarpQuant | part | Diagonal output Fisher and residual recovery per byte.
release:WarpQuant | part | Fisher-guided weight recovery.
arXiv:2506.08018 | part | Weight gradients determine KV precision.
arXiv:2610.18642 | part | Gradient-weighted absolute KV error allocation.
arXiv:2609.24298 | part | KL-guided KV bit/rank optimization.
arXiv:2610.06479 | part | Future-logit KL guides eviction.
OpenReview:Ha1JYBbjAn | part | Per-head cache precision under scale interactions.
arXiv:2605.08317 | part | Rate-distortion allocation for KV eviction and precision.
arXiv:2605.06675 | part | Separable KV rate-distortion optimization.
arXiv:2608.23599 | part | Graded cache rate-distortion allocation.
arXiv:2605.18475 | part | Global budget solver for weight precision.
arXiv:2610.29378 | different | Generated trajectories used for distillation.
arXiv:2607.00686 | part | Adjoint-weighted residuals guide numerical refinement.
arXiv:2611.26322 | part | Signed residual projections estimate target error.
arXiv:2606.09899 | part | Directional intervention effects with curvature correction.
arXiv:1807.08305 | part | Task-aware decomposition of estimation distortion.
```

# Claude: GO
I've finished checking: I opened the full texts of the closest papers and am writing the verdict now.

```
VERDICT: GO
What remains open: nobody prices recurrent-state codec error after removing the codec's mean write law, or trades that mean law's benefit against the remaining noise. The best adjoint-priced allocation (GGA+PW-S8, 4B, @44) still scores 69.83 against FP32 75.54, a gap of 5.7 points (2610.39931, Table). How much of that gap a debiased price on self-written text recovers is unknown, so that is the first measurement.

Closest works:
- GGA, arxiv.org/abs/2610.39931 (2026-10). The full HTML says the cost is the "squared Frobenius norm of ... writeback adjoint G^wb and the candidate residual ΔS^(b)", averaged over snapshots, then solved by DP under a fixed bit sum. It shares the noise price and the solver. It differs at step 1: the residual is raw, so the mean is not removed. Calibration is "32 segments from the WikiText-2 training set", not self-written text. There is no benefit term.
- Cannot Forget, Cannot Stop, arxiv.org/abs/2612.29580 (2026-12). §4.4: degradation "arises from round-to-nearest bias". §4.3: "Decay accounts for most of the error". §3.3: SR's cost is "zero-mean noise below 1 ULP", which it does not measure downstream. It shares the bias/noise split but treats the mean law as harmful. It is 16-bit only and has no byte-cap allocation.
- Joint KV+State, arxiv.org/html/2611.38968v1 (2026-11). §7.1: Gaussian noise at matched RMS costs +10.03 nats vs +1.105 for RTN. §7.3: SR "should not be used". This shows RTN error is not noise-like, but the paper has no split and no per-head widths.
- STEPQuant, arxiv.org/html/2609.38169 (2026-09). Cost L_u·d_u(b) (Eq. 8). It has no gradient and no mean/noise split, and calibrates on WikiText.
- Gramian, arxiv.org/html/2609.30950 (2026-09). It assumes zero-mean noise (Prop. 1), then itself reports lag-one correlation of up to 0.23 under RTN. No loss gradient.

Ids from the files:
2610.39931 part (step 1: residual not debiased, WikiText, no benefit term)
2612.29580 part (bias≠noise, but no cap or allocation)
2611.38968 part (noise vs RTN, uniform widths)
2609.38169 part (lifetime cost, no gradient)
2609.30950 part (zero-mean Gramian)
2611.01864 part (RTN cross terms; seen in listing only, Prop. 3 not opened)
2609.39185 part (dither vs SR; the PDF would not parse)
2608.27513 DAMP different (decay heuristic; listing only)
2610.15709 different (rounding rule, not allocation)
2610.15139 different (scale feedback)
2611.12127, 2604.12374, 2606.15007 different (16-bit SR)
2612.12939 different (pruning, calibration-window bias)
2611.35589, 2208.11580 different (weight allocation; the generic Fisher/DP pattern)

Is the need real? Yes. Six recurrent-state papers from 2026-09 to 2026-12 allocate per-head or per-unit state widths under a budget. All of them price raw or zero-mean-assumed error on WikiText. Today practitioners use GGA (+PW) or decay-ranked fp32 heads. 2612.29580 and 2611.38968 show that the mean part and the noise part act very differently: the mean part is harmful at 16 bits, and noise costs about 9× RTN at matched RMS. That is why splitting them can change rankings.

One caution: in 2612.29580 the mean law (stalled forgetting) hurts. A plan that credits it as a "benefit" must show the sign per head and per width.

Baseline a plan must compare with: GGA Eq. 8 + DP with 32 FP16 pivots, plus PW-S8, at an equal packed byte cap. Add a decay-ranked fp32-head control and an SR/dither codec arm.

Not fully seen: the GGA appendix past C.2, the 2609.39185 body and the DAMP full text.
```

