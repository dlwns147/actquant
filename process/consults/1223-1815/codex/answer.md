## A. What explains H?

My leading hypothesis is that **H places forgetting where it helps termination and preserves memory where forgetting hurts reasoning.** The evidence supports this hypothesis, but does not establish either location yet.

Facts 4–5 suggest two distinct distortions.

- **2-bit heads lose existing content.** The measured lifetime confirms substantial accelerated forgetting. Its plateau also contradicts extrapolating a constant multiplicative loss indefinitely.
- **Slow heads partially freeze.** Both erasure and incoming writes are attenuated. These effects can substantially cancel in a scalar projection onto the state while changing which information survives.

In particular, writing the exact update as \(M_0+D+X\), the fitted update is approximately
\[
(1+a)M_0+(1+b)D+(1+c)X.
\]
A gain compresses three different effects into one trajectory-dependent number. Applying it to the entire state also perturbs the protected queue.

The four-plan agreement is meaningful evidence of a causal effect of gain on finishing. It is weaker evidence of mediation under deployment. Six pairwise gaps provide only three independent contrasts, and confidence intervals covering zero do not establish equivalence. E falsifies general transport of the gain surrogate. Its discrepancy could arise from omitted update distortions, residual noise, or gains measured on different trajectories.

The facts rule out a simple monotonic preference for fewer 2-bit heads, and undermine minimizing replay error as the allocation objective. They do not establish that H's extra finishing is universally beneficial. H even finishes more often than exact.

## B. Next experiment

**Run a deployed-codec factorial with reciprocal interventions**, complementing the ongoing gain factorial.

Define \(A=\{7–10,15,16\}\), \(B=\{4–6,11–14\}\). Freeze these sets before seeing the running results.

1. H background, independently replace A widths with W's and B widths with D's, giving four arms.
2. W background, restore H's A widths.
3. D background, restore H's B widths.
4. Include unchanged W and D.

Allow unequal bytes for this causal experiment. Add two controls exchanging the same width-transition histograms as the single replacements among heads outside A/B, matched on exact decay and state magnitude.

Use 1,000 fresh non-benchmark prompts × two paired seeds × ten arms, approximately 25 GPU-hours. Bootstrap by prompt. Record completion, time to thinking exit, malformed early exits, and correct-and-finished on a separate labeled diagnostic set excluded from fitting.

Predeclare a three-percentage-point equivalence margin for gain-versus-deployed contrasts.

- **Both predicted losses and reciprocal rescues, stronger than controls, with equivalent gain contrasts:** pursue signed gain allocation.
- **Deployed effects replicate but gain contrasts fail:** retain the regional hypothesis and fit separate old-content, erase and write effects.
- **Large interaction or failed reciprocal rescue:** optimize conditional on plan background. Reject an additive head cost.
- **Neither regional effect survives controls:** abandon this localization. Investigate distributed distortions.
- **Finishing improves while correctness deteriorates:** reject finishing alone as the objective.

Treat imprecise contrasts as inconclusive and expand sampling.

## C. Width cost if successful

Measure each candidate width on common non-benchmark trajectories. Let \(z_h(w)\) be its signed gain, or the vector \((a,b,c)\) if required. Fit a regularized completion model using randomized grouped width perturbations under deployment, with separate coefficients for A, B and remaining heads.

\[
C_h(w)=-\hat\theta_{r(h)}^\top[z_h(w)-z_h(8)],
\qquad
\min_{\sum_h B_h(w_h)\le7\,\mathrm{MB}}\sum_h C_h(w_h).
\]

Here \(B_h\) includes actual storage overhead. Estimate coefficients from free-generation completion log-odds without answer labels. Restrict optimization to calibrated regional ranges, penalize malformed exits, and validate frozen plans prospectively. The factorial alone cannot identify 768 independent sensitivities.

The potential novelty is **learning where accelerated forgetting is beneficial through causal free-generation interventions**.

- [Preserving Updates in Low-Bit Recurrent State Quantization](https://arxiv.org/abs/2610.15709) addresses lost and reversed updates.
- [Cannot Forget, Cannot Stop](https://arxiv.org/abs/2612.29580) already causally connects stalled decay to reasoning truncation.
- [STEPQuant](https://arxiv.org/abs/2609.38169) allocates precision by error magnitude and lifetime.
- [DAMP](https://arxiv.org/abs/2608.27513) already combines decay-based error retention and quantization error for mixed precision.

Signed, behavior-calibrated allocation would distinguish this work from all four if it generalizes.

## D. Weakest fact

**Fact 4's claim that the remainder is uncorrelated.** Regression residuals are orthogonal to fitted regressors by construction. Temporal independence does not follow.

Using existing traces, measure residual autocorrelation and accumulated residual energy in future-read directions over 16–256 tokens against a time-shuffled baseline. This requires no new generation and could expose coherent error missed by every proposed scalar cost.