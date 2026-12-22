## Evidence

**Closed quantity** — the bit width assigned to each head, raw row or transformed row. Keep HX1017’s widths fixed throughout the investigation.

- **Published state evidence.** [STEPQuant, Eq. 16 and Table A1](https://arxiv.org/pdf/2609.38169) separates squared readout error into individual-row and cross-row terms. For Qwen at four bits, the signed cross-row contribution is 5.3%, 3.6% and 2.8% at horizons 16, 128 and 1,024. The authors use this to justify row-wise importance. Table 4 reports 61.15% average accuracy for four-bit STEPQuant versus 66.39% FP32 on Qwen3.5-9B. Neither result measures deliberately coordinated errors on our deployment.
- **Outside evidence.** Suresh et al., [Correlated Quantization, Table 1](https://proceedings.mlr.press/v162/suresh22a/suresh22a.pdf), report distributed MNIST mean-estimation MSE of 0.141 for correlated quantization versus 0.466 for independent quantization. [Local pivotal sampling, §3.1](https://www150.statcan.gc.ca/n1/pub/12-001-x/2018002/article/54953/03-eng.htm), provides a related principle. Couple nearby units’ inclusion decisions while preserving their individual inclusion probabilities.
- **Our evidence.** HX1017 + quad scores 83.8% versus 92.4% exact state on 634 items at 6,997,856 state bytes. Continuing write errors lengthen Zebra answers by 1,422 [1,091, 1,743] tokens. Removing 3.2% of residual energy along future read directions recovers 87%/97% of forced KL, while a paid correction loses its advantage (`facts.md:2–8`). Plain stochastic rounding and Weyl dither already lose substantially to quad (`tried.md:33`).

## Question and gap

**Can deliberate dependence between simultaneous write errors protect future reads without moving precision or storing corrections?**

The provisional rotation comparison (`question.md:3`) confounds changes in representable values, scales, and error direction. A positive result would support transformed storage but would leave the necessary mechanism unresolved. A negative result could reflect deteriorating low-bit scales (`facts.md:21–24`).

The alternative question isolates whether the joint distribution of errors itself provides a useful degree of freedom. If yes, develop a codec that coordinates existing codes and retains the incumbent allocation. If no, concentrate on representational precision and scale distortion.

STEPQuant measures the signed cross-row contribution produced by its own encoder. Small observed contributions could arise from cancellation between positive and negative terms even when substantial controllable cancellation remains available. The project’s directional intervention changes residual energy and uses information unavailable at deployment. Neither settles this question.

**Gain.** The measured exact-state reference gap is 8.6 percentage points. This is a reference for complete restoration, not a mathematical upper bound on alternative codecs. Recoverable accuracy from coordination and the paired noise of the cheapest applicable accuracy scorer are unknown. Forced KL cannot establish either (`facts.md:12`).

## Hypothesis

**cause** — [Correlated quantization](https://proceedings.mlr.press/v162/suresh22a/suresh22a.pdf) suggests that errors entering the same downstream aggregate can cancel through coordinated encoding. Here the aggregate changes with subsequent reads and erasures. The hypothesis is that its cross-row signs remain predictable enough for cancellation on unseen continuations.

**Proposition.** Use key-by-value state orientation. For a single write perturbation \(E\), freeze subsequent inputs and define

\[
A_s=\alpha_s(I-\beta_s k_sk_s^\top),\qquad
u_{t,h}=A_{t+1}\cdots A_{t+h}q_{t+h},
\quad W_t=\sum_{h=1}^{64}u_{t,h}u_{t,h}^\top.
\]

The recurrence follows [Gated DeltaNet, Table 1](https://arxiv.org/html/2412.06464v1). With subsequent rounding suppressed, the cumulative squared read perturbation is exactly \(\operatorname{tr}(E^\top W_tE)\), by propagating the perturbation through each update and squaring its readout.

For two rows with fixed residual magnitudes \(a,b\) in one value column and symmetric random signs, independent signs contribute zero expected cross term. Coupling their signs with product \(-\operatorname{sign}(\widehat W_{ij})\) changes expected squared error by

\[
-2ab\,W_{ij}\operatorname{sign}(\widehat W_{ij}).
\]

Each scalar retains its marginal distribution. The predicted benefit therefore depends on transferable signed cross-row structure, even when the incumbent’s observed cross term vanishes.

**Strongest rival.** Important directions are already localized in individual raw rows, or subsequent erase operations destroy predictable pairwise signs. In either case diagonal precision dominates and coupling buys little. Further, rounding feedback could reverse a genuine single-write gain (`tried.md:25–28,33`).

## Cheapest discriminating measurement

1. Reuse E-0185/E-0188 calibration and disjoint replay traces. Compute each head’s calibration mean \(\widehat W\) using the recurrence above. Freeze a maximum-weight disjoint pairing of its 128 rows with edge weights \(|\widehat W_{ij}|\). No verdict labels enter calibration (`CHARTER.md:66`).
2. On held-out HX1017 + quad writes, retain every measured residual magnitude. Evaluate three synthetic sign interventions with identical per-coordinate marginals and energy. Use independent fair signs, coupled signs prescribed above, and the opposite coupling. Compute expectations analytically from the displayed identity. Include an oracle using realized \(W_t\) with the same frozen pairs.
3. Report paired differences in cumulative squared read error, resampling whole documents for 95% intervals. Compare the calibration prediction against the diagonal model’s zero difference. Report separately the oracle advantage and the share transferred causally. This needs recorded residuals, queries, keys and gates, with no generation if available.
4. **Kill** the predictable-cancellation hypothesis if the coupled arm fails to improve on independent signs with a positive lower confidence bound on the reduction. A strong oracle with weak transfer redirects work toward predictability. A weak oracle retires pairwise cancellation itself.

This is a diagnostic intervention. Arbitrary residual signs need not correspond to legal quad codes. The supplied records contain no paired scalar values demonstrating a feasible alternative encoding, so a deployable method and accuracy forecast are premature (`PROMPT.md`, step 4). Any subsequent codec must demonstrate legal codes at unchanged bytes, survive repeated writes, and beat HX1017 + quad on paired free generation with measured throughput (`CHARTER.md:22–27,87–98`).