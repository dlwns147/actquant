1. **Mechanism.** Half right. Long-lived directions explain accumulation. They cannot alone explain the reversal, because the keys and gates are identical across widths in the CPU replay. The missing term is how rounding responds to existing error.

Let \(A_t=g_t(I-b_tk_tk_t^\top)\), \(E_t=\hat S_t-S_t\), and \(r_t=Q_w(S_t+A_tE_{t-1})-(S_t+A_tE_{t-1})\). Then exactly

\[
\|E_t\|^2=\|A_tE_{t-1}\|^2+\|r_t\|^2+
2\langle A_tE_{t-1},r_t\rangle .
\]

Use Frobenius norms. Within bins of error energy \(z\), estimate from recorded writes

\[
D_w(z)=\mathbb E[\|r_t\|^2+2\langle A_tE,r_t\rangle
-(\|E\|^2-\|A_tE\|^2)\mid \|E\|^2=z].
\]

The first attracting zero predicts the equilibrium energy under a scalar drift approximation. Iterate \(z_{t+1}=z_t+D_w(z_t)\) for finite horizons.

My hypothesis is that 4-bit rounding repeatedly reinforces surviving error while retaining enough resolution to grow with the scales. Coarser codes disrupt that reinforcement earlier. Random rounding cutting 18 to 9 supports this explanation. The supplied aggregates cannot establish it.

**Refutation.** On CPU, inject equal-energy errors in identical directions into the same exact states at each width. Measure the conditional cross term above. If 4-bit has no excess reinforcement over 3-bit around normalized energies 5–10, reject my explanation of the reversal.

2. **Method.** Use the eight pending writes as available lookahead when committing the oldest write. Let \(U\) be its unrounded result. For each representable candidate \(C\), simulate the remaining queued writes twice, starting at \(C\) with deployed rounding and at \(U\) with exact arithmetic. Choose

\[
C^*=\arg\min_C\sum_{j=0}^{7}
\|q_j^\top(\hat S_j(C)-S_j(U))\|^2.
\]

Use recorded queued queries if available. Otherwise replace \(q_jq_j^\top\) by the head’s calibration query covariance. Start at nearest rounding and optimize neighboring integer codes by coordinate descent, keeping scales fixed. No persistent residual, added decay or extra state bits. Compute cost is the main risk.

For allocation, replay each candidate width transition from its actual preceding quantized state. Price it by the increase in cumulative squared projected read error over the remaining generation divided by bytes released. Permit direct width jumps where feasible. Thus heads 16–17 could bypass 4 for long horizons yet prefer 4 for short ones. Keep X’s KV prices after calibrating both costs to common units.

A local gradient cannot predict future discrete rounding decisions or their reversal. The proposed distinction is optimizing today’s code against **future requantizations of the same state**, using already pending writes.

3. **Cheapest test.** Replay heads 16–17 for 4,096 writes with the proposed commit rule at 4 bits. Kill it if final-window mean squared read error falls less than 30% against deployed rounding. Check one unrepeated trace before scaling up. My speculative cap-.50 forecast is **490 nats and 59.0% accuracy**. Accuracy is particularly uncertain because KL does not determine answer changes.

4. **Prior art.** The greatest overlap is [When Dynamic Scaling Fails](https://arxiv.org/abs/2610.15139), [Quantizing Recurrent Language Models Is Easier Than You Think](https://arxiv.org/abs/2611.01864), and [Preserving Updates in Low-Bit Recurrent State Quantization](https://arxiv.org/abs/2610.15709). I would claim neither accumulation nor update-aware rounding as new. The queued counterfactual write objective is the novelty candidate, pending a fuller search.