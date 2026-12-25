```text
VERDICT: GO — Whether excluding head–width pairs with measured recurrent error growth improves generation over gradient-based allocation at equal memory remains open; size unknown.

The proposed decision
1. During calibration, repeatedly quantize each head’s updated state at each candidate width.
2. Measure error growth against an uncompressed trajectory, distinguishing persistent amplification from initial distortion.
3. Exclude unstable choices before minimizing estimated damage under a memory budget.
4. Deploy the resulting allocation during generation.

Closest full texts

[Low-Bit GDN Recurrent-State Quantization](https://arxiv.org/pdf/2610.39931), October 2026. Appendix C.1: “We then quantize the entire accumulated state of only the target head once, reconstruct it in FP32, and replay the fixed sequence”. Tests every head at four widths, but this single-injection diagnostic does not constrain allocation. Equation 8 prices gradient-weighted snapshot distortion.

[STEPQuant](https://arxiv.org/pdf/2609.38169), September 2026. Appendix B.5: “Both scatters measure state error under uniform INT6.” Qwen head lifetime correlates with accumulated error at 0.8004. Section 3.2 and Appendix C instead allocate using lifetime-weighted candidate reconstruction distortion. This is the closest conceptual overlap.

[When Dynamic Scaling Fails](https://arxiv.org/pdf/2610.15139), October 2026. Section 8, p. 9: “It replicates at 2B: 0 of 30 by H = 512, 12 of 30 by H = 2048.” Short tests miss failures. The study compares policies and layer protection without imposing head-specific stability constraints.

[DAMP](https://arxiv.org/pdf/2608.27513), August 2026. Section 5.1: “The score favors key channels with large local quantization errors and weak subsequent decay.” Selects a fixed number per head using predicted retention.

[Cannot Forget, Cannot Stop](https://arxiv.org/pdf/2612.29580), December 2026. Section 4.4: “Under stochastic rounding, both preserve these steps in expectation and match fp32 on every model tested.” Demonstrates that rounding can remove the apparent need for additional precision at 16 bits.

Need and decisive comparison

Hybrid-model serving teams already have effective mixed-precision methods. GGA Table 1 reports Qwen3.5-4B seven-task averages of 75.54% FP32, 69.83% GGA@4+PW-S8 and 63.67% STEP@4+PW-S8. The remaining 5.71 points establish practical headroom, not the benefit of stability screening.

First measure GGA+PW-S8 with and without the exclusion rule at identical packed bytes, codec and generation horizon. Report held-out accuracy, cutoff frequency and measured error growth. Include stochastic rounding. Numerical stability alone is insufficient: scale yoking leaves 3.57 of 5.39 excess NLL nats in When Dynamic Scaling Fails, p. 4.

On-file IDs
Full text checked above:
arXiv:2610.39931 | part | Per-width single injection; snapshot-cost allocation.
arXiv:2609.38169 | part | Accumulation measured at one width; lifetime prices candidates.
arXiv:2610.15139 | part | Horizon-dependent failure; layer-level allocation.
arXiv:2608.27513 | part | Decay-weighted local error.
arXiv:2612.29580 | part | Slow-head protection and rounding intervention.

Listing/notes only:
NeurIPS2026-LCFM-173810 | part | Scale-feedback study, layer allocation.
NeurIPS2026:173810 | part | Same scale-feedback study.
arXiv:2609.30950 | part | Gramian-weighted allocation.
arXiv:2611.01864 | part | Temporal error reinforcement and rounding.
arXiv:2611.38968 | part | Uniform widths with feedback.
arXiv:2611.12127 | part | Generation damage from bf16 rounding.
arXiv:2610.15709 | part | Preserves writes through rounding and bypass.
arXiv:2609.39185 | part | Dither changes accumulation.
arXiv:2610.29545 | part | Periodic re-encoding.
arXiv:2610.39418 | part | Rotation changes quantization error.
arXiv:2609.04490 | part | Repeated write-back damage in GRUs.
arXiv:2608.30386 | part | Decay-based checkpoint compression.
arXiv:2612.12939 | part | Finite-window sensitivity correction for pruning.
arXiv:2611.07552 | part | Heterogeneous state ranks.
arXiv:2612.28739 | part | Per-head rank from retained energy.
arXiv:2610.36617 | part | Spectral rank allocation.
arXiv:2611.34051 | different | Architectural instability during training.
arXiv:2605.07755 | part | Error readability predicts tracking failure.
arXiv:2609.04098 | different | Weight and activation quantization.
arXiv:1901.06588 | part | Accumulator-width suitability threshold.
arXiv:2208.11580 | part | Candidate losses and budgeted allocation.
doi:10.1109/9.948475 | part | Quantization density for stabilization.
doi:10.23919/ECC.2003.7085032 | part | Bits assigned to expanding modes.
doi:10.1109/TAC.1966.1098316 | part | Feedback stability criterion.
doi:10.18653/v1/2025.findings-acl.551 | part | Fixed-width Mamba state quantization.
ACL:2025.findings-acl.551 | part | Same Q-Mamba work.
pmlr:v267/chiang25a | part | Mamba state quantization.
PMLR:chiang25a | part | Same Quamba2 work.
PMLR:267/chiang25a | part | Same Quamba2 work.
OpenReview:Ha1JYBbjAn | part | Per-head KV precision and scale timing.
github:tomalmog/carrykernel | part | Residual feedback at fixed width.
sglang#51531 | part | Deployment evidence for precision-dependent cutoffs.

All five selected full texts opened. No inaccessible selected paper.
```