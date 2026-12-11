**Close NL as proposed.** On the five eligible independent arms, even the oracle misses prediction (2) at both target budgets. That triggers the proposal’s own stop rule before a GPU run. Separately, NL can exceed one even for an exactly linear model, so its value alone cannot identify curvature. [Sealed predictions](/login2-data/leesangjun/SJ/actquant/twin/codex/R14_claude.md:34) · [Feasibility result](/login2-data/leesangjun/SJ/actquant/twin/codex/R14_REVIEW_BRIEF.md)

### 1. Project rules

The proposal missed the required **selector feasibility check before registration**. Its mechanism test also introduces an unexplained cutoff, \(|\Delta\ln TR|<0.05\). It gives neither the eligible pair count nor a reason that 0.05 resolves equal damage. The brief omits the standing rules block and gives no named, admissible pair whose ordering NL predicts will reverse relative to J. [Protocol](/login2-data/leesangjun/SJ/actquant/twin/codex/PROTOCOL.md:75) · [Proposal](/login2-data/leesangjun/SJ/actquant/twin/codex/R14_claude.md:34)

The proposed joint perturbation requires no knapsack hybrid, allocation matching, benchmark calibration, document racing, or module-wise decomposition. Its numerator requires an extra model evaluation, which distinguishes it from reweighting J’s saved token losses. Its denominator is exactly TR, whose status under the no-J-variants rule remains disputed. The knapsack’s use of single-module prices supplies no evidence that its final config has low NL. [Project rules](/login2-data/leesangjun/SJ/actquant/twin/codex/PROTOCOL.md:82) · [TR ledger entry](/login2-data/leesangjun/SJ/actquant/twin/codex/LEDGER.md:102)

### 2. Ledger and novelty

I found no ledger entry for the exact second-draw ratio. The closest **in substance** is R12 branch-intervention D. Both perturb a configured network and read the resulting centred-logit variation. D used branch gates and scored **0.33 / 0.27** at the loss budgets. ISO/DAT tested local derivative preservation against FP16. H15 measured dispersion of already-propagated error. NL changes the perturbation distribution and divides by intact error. Its sharpness-like interpretation overlaps those sensitivity tests. R1 covariance pricing and H21 cancellation are relevant precedents, but evaluating all perturbations jointly does not itself assume additive module damage. [R12 and TR](/login2-data/leesangjun/SJ/actquant/twin/codex/LEDGER.md:107) · [ISO/DAT](/login2-data/leesangjun/SJ/actquant/twin/codex/LEDGER.md:92) · [H15, H21 and R1](/login2-data/leesangjun/SJ/actquant/twin/codex/LEDGER.md)

Claude’s proposed distinction, “equal J,” is insufficient. Equal J does not imply equal TR, Jacobians, or error dispersion. A distinguishing observation would be two independent arms for which intact TR ties and branch-gating D favors A, while the self-noise ratio favors B. Their downstream ordering could discriminate the predictions. The proposal identifies no such observed pair. [Proposed novelty claim](/login2-data/leesangjun/SJ/actquant/twin/codex/R14_claude.md:9)

### 3. Mathematical checks

**The linear limit holds for a ratio of population energies under matched second moments.** Write \(A_t\) for the centred-logit Jacobian at token \(t\). If \(d,d'\) are iid, independent of the calibration input, and \(z_t\) is affine, then \(\mathbb E_{t,d'}\|A_t d'\|^2=\mathbb E_{t,d}\|A_t d\|^2\). The ratio is exactly one when the denominator is positive. Equality of the full second-moment matrices suffices. Matching one variance per module does not.

**The proposed denominator conditions on one realized rounding error.** Take the linear contrast \(z(w)=w_1\), one two-weight module, and fixed error \(d=(1,2)\). The proposed Gaussian has coordinate variance \((1^2+2^2)/2=2.5\). The numerator is 2.5, the denominator is 1, and **NL is 2.5 with zero Hessian**. Shrinking both perturbations leaves that ratio unchanged. Two noise seeds estimate the numerator around this mismatched target. They cannot correct the lost direction, correlations, or bias of deterministic AWQ rounding. [Noise specification](/login2-data/leesangjun/SJ/actquant/twin/codex/R14_claude.md:21)

**The mixed Hessian term is real.** The second increment contains \(H[d,d']\) because it starts at \(\theta+d\). Independence can make that term mean-zero while its squared energy remains positive. The energy also includes the linear response, the \(H[d',d']/2\) term, and their cross-products. NL therefore cannot attribute an excess to \(H[d,d']\), or establish how error changes under an *input* shift.

**Scale-free has a limited meaning here.** A common multiplicative change of logit units cancels. Perturbation amplitude generally survives. For \(z(w)=w+w^2\) at zero and iid \(d,d'\sim N(0,s^2)\), the exact population ratio is \((1+7s^2)/(1+3s^2)\). I checked this with one million Gaussian pairs, seed 14. At \(s=0.1\) and \(s=1\), empirical NL was **1.0385 and 2.0046**, against exact values **1.0388 and 2.0000**. At FP16 itself the proposed ratio is \(0/0\).

**KV needs its own identity check.** With a fixed uniform grid, an already-rounded value \(q\), and half-step dither \(u\), ordinary rerounding gives \(Q(q+u)=q\) almost surely. Subtractive dither gives \(Q(q+u)-u=q-u\), which has nonzero variance but a different error law from the original deterministic cache. Recomputing group scales changes the operation again. A shared group step establishes neither an independent copy nor matching propagated energy, especially when perturbed weights alter the K/V values written to the cache. [Proposed KV operation](/login2-data/leesangjun/SJ/actquant/twin/codex/R14_claude.md:32)

### 4. What the selector can attain

| Budget (GiB) | Best eligible arm minus knapsack, macro points | Prediction (2) requires | Shortfall |
|---|---:|---:|---:|
| 5.155 | −1.01 | ≥ −0.50 | 0.51 |
| 5.762 | −0.92 | ≥ −0.50 | 0.42 |

Every selector that returns one of those five arms is bounded by the best arm’s measured verdict. **No score can beat the knapsack or satisfy prediction (2) on this pool at either budget**, even with perfect pairwise ranking. The failure settles the registered proposal. It leaves NL’s ranking accuracy unmeasured and says nothing conclusive about attainable performance in a fresh candidate pool or on fresh verdict items. [R14 feasibility result](/login2-data/leesangjun/SJ/actquant/twin/codex/R14_REVIEW_BRIEF.md) · [Stop rule](/login2-data/leesangjun/SJ/actquant/twin/codex/R14_claude.md:38)

### 5. Panel forecast

| Qwen3 budget (GiB) | J observed | NL forecast |
|---|---:|---:|
| 4.548 | 0.60 | 0.55 |
| 5.155 | 0.31 | 0.48 |
| 5.357 | 0.88 | 0.60 |
| 5.762 | 0.45 | 0.50 |

These are judgmental forecasts for the sealed **lower-NL-is-better** direction. Dividing by intact TR can remove damage magnitude that helped TR rank pairs, while structured-rounding mismatch and two-seed variation can still order arms. I therefore expect rankings closer to chance than intact TR’s and predict failure of all three numerical thresholds in prediction (1). The falsifier for that forecast is the frozen panel judge on the same eligible pairs as J, with half-credit ties and paired item-bootstrap differences. No panel NL measurements were made. The workspace is read-only, so this review is delivered here. [Panel measurements](/login2-data/leesangjun/SJ/actquant/search/PROJECT.md:421) · [Panel judging rules](/login2-data/leesangjun/SJ/actquant/twin/codex/PROTOCOL.md:75)