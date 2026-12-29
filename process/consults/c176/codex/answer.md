1. **Cause: loss of a write that will be read much later.** Opening the JSON establishes an obligation to resume the outer object after the reasoning string. I suspect quantisation corrupts its encoding. Raising precision preserves subsequent writes but cannot reconstruct that one. Thinking rarely establishes this particular obligation.

   Measure the delayed leverage of a write, on a fixed reference continuation:
   \[
   L_{ht}=\sum_{u=t+128}^{t+2048}
   \left\langle\nabla_{S_{ht}}\log p(x_u|x_{<u}),
   Q_2(S_{ht})-Q_6(S_{ht})\right\rangle_F^2.
   \]
   Differentiate through subsequent recurrence and attention, including paths through later KV writes. Predict a peak near the opening, with substantial contribution from the distant comma. This identifies candidate heads, **not necessarily slow heads**. A fast head can transmit an error into longer-lived memory. Facts 2–4 identify a vulnerable interval, not its carrier. Changed wording alone remains a serious alternative.

2. **Price the current write by its predicted future leverage.** On unlabelled, teacher-forced model texts, compute the above for every adjacent width pair, replacing the error by \(Q_b-Q_a\) for \(a>b\). Include immediate effects by starting the sum at \(t\). Fit a separate ridge regression per transition to predict this sum from the frozen model’s residual entering the layer, with penalty chosen by held-out squared error. Clip predictions at zero. No future tokens at deployment.

   At each token, before storing the update, price each state downgrade by predicted damage divided by bytes saved. For KV retain X’s prices for already stored entries, adding the corresponding predicted write damage for new entries. Start from highest available widths (old KV cannot recover), greedily downgrade the cheapest eligible transition until feasible. Re-encode state from its actual previous contents. A head rises whenever its newly expensive writes displace cheaper cuts elsewhere.

   X averages away **when** an error is introduced relative to a consequential future read. This rule does not derive beneficial early compression. For that, retain XC’s terminal-plan initialisation as an explicit hypothesis, releasing those initial restrictions when predicted marginal damage exceeds the current budget’s clearing price. Neither the shortening nor its onset follows from fidelity.

3. Closest from the supplied record is STEPQuant’s lifetime sensitivity, alongside PM-KVQ’s growing-budget allocation. The proposed distinction is causal prediction of **write-specific** future damage and reversible state allocation competing with irreversible KV cuts.

4. **Refutation.** Replay 40 previously malformed puzzles on identical corrected tokens through the missing comma. Compare early versus late rise, then transplant early-rise recurrent state alone, KV alone, and both at the late boundary. Measure comma log-odds against the observed erroneous token. Kill the memory explanation if both-memory replacement restores less than 25% of the free-generation-associated deficit on matched prefixes, or there is no positive matched-prefix deficit. Forecast a positive deficit on 30/40, with recurrent state alone recovering over half the aggregate gap. Cheapest check: backpropagate just the comma margin and plot signed write contributions against position.

5. **Yes, conditionally.** Require a win at 16K .50 against both prompt routing and first-full XC, on completed correct answers, with the same cap and decoding cost reported. At 8K routing already wins. If the leverage peak fails, investigate how early wording changes later syntax before building another allocator.