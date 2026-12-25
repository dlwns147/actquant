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