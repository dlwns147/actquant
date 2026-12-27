**The contribution today is the joint allocation rule.** It uses one damage-per-byte queue to decide which recurrent-state or KV head to lower next as memory fills. At N4, releasing state bytes buys useful generation time. By PM-KVQ’s cutoff, Y has at most 111 correct answers versus 112 for PM-KVQ. Substituting GGA+PW’s squared-gradient price gives identical reach, state rank correlations of .97–.99, and only 5–10% more predicted damage by our own measure. The evidence supports the joint allocation rule as a practical contribution. A benefit specific to our price remains unproven.

**Price the bytes needed to finish correctly.** For a candidate demotion \(a\), compare continuation plans \(p\) and \(p+a\) from the same prefix. Let \(T_p\) be natural completion time, \(A_p\) indicate a correct final answer, and \(n_p^*\) be the last feasible token. The score to minimize is

\[
\frac{\mathbb E[A_p\,1\{T_p\le n_p^*\}]
      -\mathbb E[A_{p+a}\,1\{T_{p+a}\le n_{p+a}^*\}]}
     {\text{bytes freed at the decision}}.
\]

To put length and storage in the same currency, let \(B_p(t)\) be peak ledger bytes through token \(t\). The change in bytes needed to finish is
\[
[B_{p+a}(T_p)-B_p(T_p)]
+[B_{p+a}(T_{p+a})-B_{p+a}(T_p)].
\]
The first term changes storage at the old length. The second prices the changed length using the new plan’s ledger. The score keeps the actual cap threshold and gives premature wrong answers zero credit.

Estimate with paired free continuations, shared sampling randomness, the normal stop rule, and the final-answer grader. Each arm can stop at its own cap for the score. Measuring the byte decomposition on cut texts requires following them beyond the cap with the same quantization policy or reporting bounds. Paired score differences are −1, 0, or 1 before dividing by bytes, so rare flips and small demotions make head rankings noisy. Direct estimation costs two continuations per pair, with baseline reuse across candidates. This measures a quantity the GGA+PW price in `comp191.py` omits. Broader novelty remains open.

**The records argue against an additive head score.** E-0194 step 22 found a −6.5-point interaction. Step 23’s published forgetting improved accuracy at fixed widths. Step 24’s closing-based selection also increased wrong finishes by 13.4 points. Step 37 gives a cheap published control in uniform doubled decay. Step 44’s headwise sum misranked E77’s structural damage. Step 142 improved accuracy by 7 points with the same KV schedule and 7.6 MB extra, leaving the equal-cap question open.

**Cheapest kill test.** Use `reach190.py` and saved N4 `.50` runs to cross-score completed outputs at both cutoffs and bound unresolved cut cases. Use `comp191.py` to identify actual queue disagreements for any follow-up. Saved outputs screen the mechanism. A criterion test needs paired continuations at those disagreements, with codec and cap fixed. Set a 3-point minimum gain in correct finishes. Kill it if the held-out paired 95% upper bound falls below +3 points.