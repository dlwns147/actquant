**Keep D2, but separate the causal mechanism from the feasibility of predicting it at write time.** The proposed experiment conflates these questions. A negative result could discard the right mechanism because recent queries are a poor predictor of future reads.

### What the evidence establishes

- The corrected HX1017+quad experiment shows that stopping future quantization rescues termination, and restoring J alone outperforms restoring everything by 5.5 pp [1.0, 10.5] on non-benchmark prompts. This establishes a real interaction to investigate, but does not identify its mechanism.
- The strongest format result comes from **B2T**, where stopping quantization at the answer boundary restored retention from 27.1% to 100%. HX1017 may have too little format damage to distinguish the proposed interventions.
- The byte-neutral Wq03 exchange retained only approximately 50–63% of the wider recipient's benefit. Predicting donor damage is therefore essential to the cost-model question.

These are recorded in `experiments/E-0184/results.jsonl`. They support the direction in `process/review/1221-1545/findings.md`, including its fresh B2T reproduction and prospective exchange tests, both missing from this plan.

### Change the experiment

**1. Make Exp 0 discriminate between mechanisms.** On fresh, fixed histories, measure the actual quad write residual and its propagated contribution to subsequent reads. Compare three predictors within matched heads and widths:

- Residual energy alone.
- Future-query-weighted propagated residual energy, using observed future queries as a diagnostic oracle.
- The same quantity estimated using only information available at write time.

Include the output-sensitivity-weighted version proposed in `process/consults/1221-1235-mechcost/compare.md`. A large state read can have negligible downstream effect. Measure whether the causal estimate captures the oracle's ordering before spending GPU-hours intervening on it.

Verify the residual location against the PureWrite queue. `experiments/E-0184/code/br184b.py` distinguishes the encoded old state from the effective state including queued updates, and `br184q.py` explicitly disables re-encoding because of dither-phase correctness. Require a zero-intervention replay to reproduce the deployed path bitwise.

**2. Add an oracle arm to Exp 1.** Compare removal along actual future-read-sensitive directions, causal recent-query directions, weakly visible directions and random directions. Match removed energy and remaining residual energy within each write. Fix the subspace rank and report attainable removal energy, since a full-rank recent-query span leaves no orthogonal control.

Use the oracle on common forced continuations for diagnosis. Use causal interventions for free generation. A positive oracle result with a negative causal result calls for better prediction of future reads. A negative oracle result with adequate intervention strength favors testing downstream sensitivity or nonlinear branching. An inconclusive interval alone cannot reject the mechanism.

In parallel, reproduce the fresh B2T format deficit and measure HX1017's available retention headroom. Treat 4K no-stop as a local diagnostic only. `process/goal_sources.md` G-110 records only 0.70 sign agreement between 4K and 16K MATH comparisons.

**3. Test width prediction before committing to DP or a new codec.** Freeze a small set of equal-byte donor/recipient exchanges where the proposed model disagrees with conventional costs. Measure each side separately and together, including answer retention. Directional rescue establishes sensitivity, while these exchanges determine whether that sensitivity predicts the marginal benefit of changing width. This is the shortest route to G-80 and G-107.

Keep Exp 2's factorial, but defer expensive divergence swaps until the factorial or prospective exchanges show interaction. Replay both alternative tokens from the same pre-divergence state under both precision conditions. Signed error reinjection alone cannot distinguish token-mediated effects from subsequent state feedback.

The ideas round was still incomplete when inspected, so its individual proposals and disposition could not yet be assessed.

```
next: change the step: separate oracle future-read sensitivity from causal prediction, reproduce fresh B2T retention, and require prospective equal-byte exchange predictions before DP.
why: experiments/E-0184/results.jsonl establishes ongoing-write damage, donor costs and the corrected all-versus-subset anomaly. process/review/1221-1545/findings.md D2 requires retention reproduction and prospective exchanges. Neither record establishes recent-query predictability.
test: Use Exp 0's <0.5 GPU-h allowance for fixed-history oracle versus causal versus energy comparisons and replay parity. If the oracle separates but the causal estimate fails, improve the predictor. If both separate, proceed to matched interventions and held-out exchanges. If the oracle fails despite adequate signal, prioritize downstream sensitivity and branching. Reproduce B2T retention before interpreting answer-phase nulls.
blocker: step.md Exp 1 and its stop rule use failure of a recent-query proxy to reject future-read sensitivity. That inference is unidentified. experiments/E-0184/code/br184q.py also explicitly disables re-encoding, so demonstrate phase-correct residual intervention and null replay parity before the main run.
```