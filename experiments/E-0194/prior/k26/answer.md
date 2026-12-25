# Codex: GO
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

# Claude: GO
```
VERDICT: GO
What is still open: no published allocator measures how each head's state error actually grows over many steps at each candidate width and drops the widths that diverge. GGA, STEPQuant, DAMP and QBitDelta all predict persistence from one-step residuals weighted by decay or an adjoint. How many of GGA's chosen low widths (e.g. 369 INT2 heads at 4B, 2610.39931 Table 2) would fail such a test is unmeasured (size unknown). That count is the first measurement.

Closest works (all full text opened unless marked):
- GGA+PW, arXiv 2610.39931 (2026-10), https://arxiv.org/html/2610.39931 (read up to character 100k). Shares per-head widths and a global DP under a byte budget. Differs at the stability step: its cost is the "single-perturbation quantization residuals ... into an approximate head-level risk" (§4.2.2). It has no width-exclusion test, and App. A notes that finite-precision deployment does not guarantee that errors decrease.
- STEPQuant, arXiv 2609.38169 (2026-09), https://arxiv.org/html/2609.38169 (the PDF would not parse; read the HTML up to 100k). Persistence is analytic: "error retention factor after j updates ... exp(jℓ_u)" (Eq. 6), weight L_u (Eq. 7), budgeted Eq. 8. It never runs a closed-loop error test.
- Scale-state feedback, arXiv 2610.15139 (2026-10), https://arxiv.org/html/2610.15139. Shows instability depends on width: "INT8 is safe at every horizon measured, INT5 degrades gradually, INT4 collapses, and INT3 fails immediately" (§4). Uses the state norm only as a diagnostic and works per layer, not per head. Its remedy is a scale ceiling or persistent scales, not width selection.
- Easier Than You Think, arXiv 2611.01864 (2026-11). Prop. 3: RTN errors "reinforce one another" across steps. It injects one INT4 error per decay group (Fig. 3c). Its allocation promotes the slowest-decaying half of heads from INT4 to INT6. No instability threshold.
- DAMP, arXiv 2608.27513 (2026-08). Eq. 15 is an analytic decay-weighted risk over 256 steps. It chooses only between FP16 and INT8+SR. 4-bit is "impractical" (§6.2).
- QBitDelta, Research Square rs-12098009. Seen only as a search abstract (the page would not open). Per-head widths scored by error persisting until later queries. No stability test is mentioned.

Ids from the files:
2610.39931 part (cost step) | 2609.38169 part (persistence step) | 2608.27513 part (persistence, INT8/FP16 only) | 2610.15139 = NeurIPS2026-LCFM-173810 part (instability per width, per layer, not used for allocation) | 2611.01864 part (accumulation, decay-based allocation) | 2609.30950 part (Gramian weight, analytic) | 2610.29545 part (one-rounding retained error per head) | 2612.29580 part (protects slow heads, only at 16-bit) | 2208.11580 part (measured cost at each width + DP, no recurrence) | chao-dyn/9606014 part (finite-size error-growth rate = the proposed test, in another field) | 2611.34051 different (erase norm >1 → expansive heads possible, no quantization) | 2605.07755 different | 2611.38968 different | 2610.15709 different | 2611.12127 different | 2609.04098 different | 2609.04490 different | 1901.06588 different | doi:10.1109/9.948475 different | doi:10.23919/ECC.2003.7085032 different | doi:10.1109/TAC.1966.1098316 different

Is the need real: yes. Every allocator that goes below 6 bits (GGA, STEPQuant, QBitDelta) assigns 2–4-bit heads using single-step proxies, and 2610.15139 shows 3–4-bit state can collapse over a long decode. Today practitioners avoid the risk with persistent calibrated scales, by protecting the first recurrent layer (2610.15139 §10), and with FP16 pivots (GGA, STEPQuant). The analogous old practice, word-length optimization of fixed-point recursive filters with a stability constraint (Hilaire et al.; Garcia & Volkova), was seen only in search listings.

Risk to note: with static scales, 2610.15139 finds the state norm stays near the reference. So the screen may exclude almost nothing under the GGA+PW codec. Measure that before building on it.

Baseline a plan must beat: GGA+PW (adjoint-weighted cost, global DP, FP16 pivots) at equal packed bytes, plus the persistent-scale rule from 2610.15139.
```

Sources: [GGA](https://arxiv.org/html/2610.39931) · [STEPQuant](https://arxiv.org/html/2609.38169) · [Scale-state feedback](https://arxiv.org/html/2610.15139) · [Easier Than You Think](https://arxiv.org/html/2611.01864) · [DAMP](https://arxiv.org/html/2608.27513) · [QBitDelta](https://www.researchsquare.com/article/rs-12098009/v1) · [Garcia & Volkova IIR ILP](https://arxiv.org/pdf/2108.01565) · [Hilaire et al. word-length](https://hal.sorbonne-universite.fr/hal-01076043/document)

