## 1. Harm

A cut destroys predictive commitments accumulated in memory, sometimes sharpening open choices while weakening settled deductions or a compulsory comma. Refute this if W damages settled predictions as broadly as V during thinking, or shows no concentrated damage during serialization.

## 2. The price

For every prefix, define

\[
d_t(p,q)=\sum_i p_t(i)^2
\left[\log\frac{p_t(i)}{q_t(i)}\right]_+^2,
\qquad
J=\mathbb E_{\text{text}}\sum_t d_t.
\]

Use natural logs and complete teacher-forced continuations, including answers. No token classes or fitted constants.

Imagine two independent uncut continuations drawn at the same prefix. Their agreement on \(i\) has probability \(p_i^2\). Charge the squared extra surprisal of preserving that agreement. Sharpening another choice cannot reimburse its loss. Equal-entropy substitutions still cost.

The sum is the expected cumulative squared damage to these agreements. It is additive over disjoint stretches, independent of segmentation, and preserves a single catastrophic loss. Squaring makes independent centered perturbations approximately additive across heads locally and gives large isolated failures leverage. This is a modeling hypothesis, not a uniquely implied loss.

**Forecast, thinking only**

\[
A<G<W<Q<P<D2<V<F<C2.
\]

D2/P/V are close. On complete short puzzles I expect W to overtake Q, possibly P, with the largest serialization increment among A/G/W/V/F. Long reasoning should restore W’s advantage over V. The supplied aggregates cannot determine these rankings exactly.

## 3. Individual prices

Replay all 3,200 individual width choices on three shared, distinct 4,096-token calibration windows, retaining per-position costs. Include one window spanning serialization. This costs eight GPU-hours nominally. Share uncut rows.

Spend another three hours on 360 joint replays over ten fresh windows, covering the nine named groups and 27 randomized mixed state/KV allocations. Reserve one hour for overhead.

Expect substantial text noise, particularly for rare syntax, and systematic underpricing from coherent errors. Bootstrap texts, report rank stability, and compare joint \(J\) with summed singleton predictions on identical prefixes. Reject additive allocation if median absolute relative error exceeds 30% on nonzero held-out groups.

## 4. Timing

Wait until memory binds. Earlier cuts incur extra nonnegative exposure without useful capacity. At time \(s\), estimate each downgrade’s incremental price by

\[
\frac{\sum_{u\ge1}\Pr(T\ge s+u\mid T>s)
[\hat d_{\rm lower}(u)-\hat d_{\rm current}(u)]}
{\text{bytes released now}}.
\]

Estimate survival from ungraded continuations and age curves from replay. Recompute one shared queue after each cut. KV savings grow with context. State exposure grows with remaining lifetime. This assumes delaying preserves the same future options.

## 5. Kill test

Use the ten fresh windows from independently generated puzzles with changed schemas and clue distributions. Freeze the formula first. Require all six harmful groups above W/G/A during thinking and W’s median serialization increment at least twice G’s. Forecast both pass. Failure of either kills the proposal before accuracy testing.

Nearest work includes [PM-KVQ](https://arxiv.org/abs/2505.18610), [GGA+PW](https://arxiv.org/abs/2610.39931), and [joint hybrid quantization](https://arxiv.org/abs/2611.38968).