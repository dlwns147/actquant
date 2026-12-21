**Change stage 1 to test whether the causal correction is too strong before paying for a new covariance predictor.** Keep the value-side and read-time ideas. Both address genuinely different causes of the oracle gap.

### The strongest alternative is already visible in the records

The premise of H1 needs correcting. In `experiments/E-0186/results/pilot3_qwen_b7.json:150–175`, the causal V arm has a removed-component read-energy ratio of **1.135**, with true read-error reduction of **0.135**. The uncapped V projection actually increases read error by 8%. The corresponding uncapped oracle reduces it by 88%.

Those measurements suggest a cheaper rival explanation. The causal direction contains useful information, but applying its full correction destroys cancellation with the remaining error.

For a stored correction \(D\), define \(a=\|D\|_\Omega^2/\|E\|_\Omega^2\) and \(b=1-\|E-D\|_\Omega^2/\|E\|_\Omega^2\). Scaling the correction by \(s\) gives reduction

\[
g(s)=s(a+b)-s^2a.
\]

The recorded V aggregates imply an optimum of **\(s=0.560\)** and **35.5% read-error reduction**, versus 13.5% at unit strength. This is an in-sample diagnostic on the simplified E-0186 codec. It establishes neither held-out KL gain nor transfer to HX1017. It does establish a strong, cheap control missing from the proposed experiment.

### What I would run

1. **Add a calibration-fitted scalar V correction.** Estimate the coefficient from aggregated signed cross terms on disjoint HX histories. Freeze it before replay. Compare against V, E-SVD and the proposed QERA arms. If scaling closes the gap, pursue the simplest funded implementation. If QERA wins, the additional computation has earned investigation.
2. **Separate fixed-rank performance from matched-energy attribution.** QERA minimizes an unconstrained weighted rank-8 objective. An energy cap changes that objective and removes the claimed optimality guarantee. Report native rank-8 results and a separate common-energy comparison. `E-0185/log.md` records why unequal removal invalidated the earlier fold attribution and how r46 repaired it. `E-0186/code/h186.py:26` likewise excludes V from its matched-energy group.
3. **Keep H2, with a realizable precision check.** The closed recurrence is the strongest architectural idea here. Its algebra supports exact protection in exact arithmetic. The proposed 512-byte sidecar requires 8-bit storage, which introduces fresh recurrent error. Run an 8-bit sidecar alongside the ideal one for any surviving basis, including scales in the accounting. A successful ideal projection alone cannot establish deployability.
4. **Keep H3 as a read-only intervention.** Apply it before output normalization while leaving the state writes unchanged, as the outside proposal specifies in `step.md:287–295`. Its parallel oracle is an upper bound for scalar squared-error estimation. It does not bound KL improvement under downstream anisotropy. Use the frozen coefficient’s measured KL as the deployment decision.

### Assessment of the ideas round

H1 has a sound mathematical motivation and a relevant prior in QERA. Its strongest untested rival is correction strength. The recorded static and EMA capture results (`E-0185/log.md`, r51) justify postponing another basis search. They leave the quality of a predictor under the actual error objective open.

H2 has the clearest route to hardware-friendly implementation because it avoids a per-write eigensolve. H3 has the lowest incremental storage cost. Both deserve the proposed simultaneous screen. Deferral belongs in E-0187, and the literature scout supports setting aside diagonal Gramian allocation as the central novelty. The current-query arm is useful as a local timing control, although a Qwen forced-window result cannot explain the published Mamba-2 perplexity result by itself.

Finally, preserve budget for the funded comparison. `CHARTER.md` and `process/goal_sources.md` G-80 and G-97 make equal measured memory, long-generation accuracy and hardware feasibility decisive. An unfunded rank-8 improvement is mechanism evidence. Carry the cheapest successful control into stage 2 even if its explanatory hypothesis loses.

```text
next: change the step: add calibration-fitted scalar V, separate native-rank and matched-energy tests, and check quantized H2 before promotion.
why: E-0186/results/pilot3_qwen_b7.json:150–175 implies 35.5% attainable in-sample read-error reduction by scalar attenuation versus 13.5% observed. E-0185/log.md r46 establishes the importance of energy matching.
test: Compute scalar optima from existing aggregates at zero GPU cost, then fit on disjoint HX calibration traces and add one paired arm to the 8 T + 8 S replay, roughly 0.3–0.5 GPU-h marginally at the proposed rate. If scaling matches QERA, fund scaling first. If QERA wins, pursue the weighted criterion. If both fail while X succeeds, prioritize H2/H3.
blocker: step.md:17–29 combines an energy gate with unconstrained QERA optimality and calls an 8-bit recurrent sidecar exact. Those comparisons cannot establish the proposed optimality or deployment claims without separating the interventions.
```