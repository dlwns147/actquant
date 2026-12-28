## 1. Root cause

**Hypothesis.** W weakens persistent but dispensable reasoning, whereas V and much of C carry precise distinctions between competing facts that quantization corrupts even when their average retention is unchanged.

\[
\Delta U_{hb}=\alpha R_{hb}-\beta F_{hb},
\qquad
F_{hb}=\mathbb E[(\nabla_{S_h}m^\top\delta S_{hb})^2].
\]

\(R\) measures release from persistent memory, \(m\) is the log-probability margin of a correct deduction over a competing incorrect deduction, and \(\delta S\) is accumulated codec error. Preserving a vector’s projection onto its old value does not preserve its projections onto future queries.

**Refutation.** At matched half-life, V and C at three bits show no greater deduction-margin damage than W at two bits, or that damage fails to predict held-out fork accuracy.

## 2. Method — price the return from advancing a cut

Measure on calibration replay, with deployed PW and correction unchanged,

\[
R_{hb}=\sum_{k=1}^{H}(r_h^k-r_{hb}^k),
\]

where retention factors are measured old-content coefficients and \(H\) is the physical generation limit. Compute \(F\) using correct and incorrect answer alternatives from calibration solutions and generated puzzle constraints. For KV use the same margin measurement and \(R=0\).

Fit \(\alpha,\beta\ge0\) separately by task through least squares on paired calibration fork accuracy differences, using sums of the two features over intervened heads. Include calibration KV forks. Validate by withholding entire intervention arms. No intercept because an unchanged codec has zero effect.

For current width \(a\), candidate width \(b<a\), define

\[
v_{hab}=\alpha(R_{hb}-R_{ha})
-\beta(F_{hb}-F_{ha}).
\]

At initialization take each head’s highest-value width if its value exceeds staying put. At memory pressure choose the largest

\[
v_{hab}/[B_{ha}(t)-B_{hb}(t)]
\]

across all lower widths, state heads and individual K/V heads. Recompute after each cut. Bytes come from the allocator. Zero is break-even. No fitted threshold.

The contribution is **separating beneficial recurrent displacement from destructive read corruption and spending the resulting early byte savings to postpone destructive cuts**. W releases 1.87 MB, approximately the cost of protecting V at eight bits until later.

## 3. Reviewer objection

Yes, W might simply induce forgetting and premature commitment. Measure correct-answer margins and previously established fact accuracy at identical generated lengths, with forced answer extraction regardless of EOS. If only completion improves, withdraw the stronger reasoning claim.

## 4. Nearest work

[Forget Faster](https://arxiv.org/abs/2611.40077) directly changes decay. [GGA+PW](https://arxiv.org/abs/2610.39931) prices unsigned sensitivity. [Joint KV/state quantization](https://arxiv.org/abs/2611.38968) studies fixed allocations. None establishes this signed allocation rule. Novelty is thin unless its predicted head ordering transfers.

## 5. One next run

**8K, .50, paired seeds, six GPU-hours maximum.** Compare X, proposed rule, identical rule forced to wait for full memory, and random early heads matched by width and bytes. Use equal paired item counts within available throughput.

Forecast versus X **maths +12 points, puzzles +2**. Kill if pooled improvement is ≤0. Reject early timing as the contribution if forced waiting matches it.

Weakest point is identifying two transferable coefficients from few, strongly correlated intervention arms.