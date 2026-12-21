## Evidence

**Closed quantity:** the write-time choice of which key-space directions to protect against future reads. Changing the predictor, ranking or construction of that basis remains inside the existing decision.

Huang et al. retain recent pure writes separately and quantize historical state. On Qwen3.5-4B/9B, GGA+PW-S8 achieves 69.83%/78.63% seven-task averages ([GGA+PW, abstract](https://arxiv.org/abs/2610.39931)). Wang et al. explicitly protect a query-derived subspace during key quantization ([SQuat, abstract](https://arxiv.org/abs/2503.24358)).

Our deployed HX1017+quad uses 6,997,856 state bytes. Removing residual components along eight future-read directions recovers 87–97% of forced-window damage, despite touching 3.2% of residual energy. Past-read protection reaches 0.82 against 0.95 oracle recovery. Repeated intervention is necessary (`facts.md:3–10`).

Crucially, E-0185 implements its oracle through an external additive correction to the read, leaving the codec's re-encoding unchanged (`experiments/E-0185/results/prereg.md:10–15`). This permits a different question about the information available when the read actually occurs.

## Gap

**How much of the damaging accumulated read error is predictable from the corrupted historical read itself, once the current query and erase operation are known?**

The oracle establishes that correcting particular read outputs helps. Its construction retains the original residual externally. Neither the oracle nor the causal-basis experiments establish how much correction can be inferred from ordinary decoder observables without retaining that residual (`facts.md:6–13`).

The distinction matters because accurate read-direction prediction could be unnecessary if the corruption has a predictable component in value space.

Measured exact-state headroom on 350 development items is 79.71% → 88.00%, or **+8.29 pp [4.00, 12.57]**, including ZebraLogic +13.33 pp and MATH +4.50 pp. This is an empirical reference for recoverable damage, not a mathematical ceiling (`experiments/E-0185/results/dev_verdict.json:1–88`).

The cheaper forced-window comparison on eight T histories gives oracle-minus-causal KL recovery 0.00886 [0.00599, 0.01157]. The zero-intervention comparison is −0.00015 [−0.00130, 0.00098] (`experiments/E-0185/results/foldm.json:42–47,78–83`). Recoverable accuracy and scorer noise for the proposed measurement are unknown.

## Hypothesis

**Cause.** Repeated dithered storage makes the historical read a noisy measurement of its clean counterpart. Some accumulated corruption should therefore point along the observed historical read, even when individual storage errors have zero mean.

The outside mechanism is linear minimum-square estimation. The [MIT projection theorem, §2.5](https://ocw.mit.edu/courses/6-241j-dynamic-systems-and-control-spring-2011/996025f6db0d90b00f11c44fc49b85f9_MIT6_241JS11_textbook.pdf#page=16) characterizes the optimal estimate by orthogonality of its remaining error to the observation. Rapp, Dawson and Goyal demonstrate that explicitly estimating from subtractively dithered observations improves reconstruction over conventional estimators under their Gaussian measurement model ([abstract](https://arxiv.org/abs/1811.06856)). Their observation model requires testing here.

For head \(h\), define the observable historical contribution and oracle correction at step \(t\) by

\[
z_t=O_{t-1}^{\top}A_tq_t,\qquad
c_t=D_{t-1}^{\top}A_tq_t,
\]

using E-0185's full-removal shadow \(D\). Exclude PW contributions and the current pure write from \(z_t\).

For any finite second moments with positive denominator, the best scalar estimate of \(c_t\) from \(z_t\) is

\[
\widehat c_t=\gamma_h z_t,\qquad
\gamma_h=\frac{\mathbb E[z_t^\top c_t]}
{\mathbb E[\|z_t\|^2]}.
\]

Expanding the squared estimation error gives the formula and a reduction of \((\mathbb E[z^\top c])^2/\mathbb E\|z\|^2\). If \(z=s+n,\ c=-n\), and clean signal and noise are orthogonal in expectation, then \(\gamma_h<0\) whenever noise has positive energy. This prediction requires no future-read basis.

**Strongest rival.** The consequential corruption changes the direction of the historical value vector. Its component parallel to the observation is negligible or behaviorally harmless. The oracle succeeds by restoring information unavailable from the observed vector. Prior replay error already failed to predict deployed accuracy for stochastic rounding (`tried.md:40`).

## Cheapest discriminating measurement

1. Reuse the E-0185 calibration split and forced-window definitions (`experiments/E-0185/results/prereg.md:18–20,76–80`). Record \(z_t,c_t\) for every quantized head using the existing full-removal shadow. Fit one \(\gamma_h\) per head by the ratio of summed inner products above. Freeze before testing.
2. On disjoint T and S histories, compare unchanged HX1017, full correction, the frozen estimate, and an offline oracle retaining only the component of \(c_t\) parallel to \(z_t\), defined as zero when \(z_t=0\). Include the complementary perpendicular component and a single pooled coefficient as controls. Apply corrections every step before output normalization, leaving state writes unchanged.
3. Report held-out correction energy explained and paired E-0185 forced-window recovery relative to full correction, separately for T and S. Bootstrap whole histories. Use KL solely for this existing mechanism diagnostic (`CHARTER.md:54,58`).

**Kill result.** If even the parallel-component oracle recovers less than half the full gain with its upper confidence bound below half, discard scalar read estimation as an explanation for most of the oracle gain. If the parallel oracle succeeds but frozen coefficients fail, discard the stationary per-head explanation. If pooling matches per-head estimation, discard head specificity.

The observable correction would require at most 98,304 additional scalar multiplies per token and 1,536 bytes of shared FP16 coefficients, assuming the historical contribution is separately available. Separating that contribution in the packed kernel, measured peak memory and throughput remain unverified (`facts.md:3`; `CHARTER.md:22–27`).

**Stop at measurement.** No cited record contains the required signed read-error moments or a concrete head where the estimated correction differs beneficially from the incumbent. Consequently, a deployable remedy and its predicted accuracy are premature (`gap.md:14–18,31–34`).