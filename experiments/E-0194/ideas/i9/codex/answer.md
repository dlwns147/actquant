## 1. Judgment of the proposals

**A — Keep the predictor, question the derivative.** Measuring and refitting on allocations the search itself selects directly addresses the failure of random-plan regression. But one backward pass supplies 832 local derivatives, not 832 observations of finite width changes. The proposal dies if those derivatives fail to improve predictions on selected continuations over X, even when anchored at measured KL.

**B — Keep the first-order ablation.** Comparing the refreshed squared score with and without the KL derivative isolates the value of the new term. Clipping negative derivatives discards genuine cancellation, and four equal stages violate the user's “no hand-set values, no heuristics.” At 185 seconds per text, four 32-text passes already cost **6.58 GPU-h**, before validation.

**C — Best first experiment.** Replaying competing continuations from identical stored memory measures the consequence of a decision, including future cuts displaced by growing KV. Its weakness is proposal coverage. N and X could both miss every advantageous continuation, and a single release could have negligible leverage. The claimed 967 tokens/s came from 200 concurrent generation slots, so the replay cost remains unverified.

**D — Keep the refreshed squared score as a control.** It changes the pricing point while preserving X's functional. But a common twelvefold multiplier would leave the queue unchanged, and the alleged twelvefold error compares predicted KL with measured correctness across different codecs. Neither establishes actionable misranking. Bisection also has no demonstrated convergence guarantee.

## 2. What survives

The premise needs correction. At 7 MB, eight-head JSD with KV3 beat GGA+PW's DP by 3.5 points [0.5, 6.5]. No universal explanation for every loss survives.

The strongest common explanation is **search exploits errors in estimated marginal damage**. A fitted predictor ranked unseen sets at .914, yet its optimized gradual queues incurred 6.1% [4.8, 7.6] more KL. Sampling noise alone is unproven. Refute selection bias by showing that selected cuts have no greater optimistic prediction error than matched random legal cuts on independent texts.

The remaining disagreement concerns X itself. If sensitivity changes at the reached allocation, alternative late continuations should reverse X's predicted ordering. If earlier irreversible writes dominate, changing subsequent choices should recover little. The cited `r3759` log still contains only startup information. Its freeze experiment can establish lag, although lag and misranking can coexist.

## 3. What to measure next

**Run C once before building A.** Step 240b supplies a specific opportunity. N lost 18.2% at 6 MB but gained 15.9% at the N8 .50 endpoint on direct cuts.

At N8 .50, checkpoint X immediately before its first state transition to 2 bits. Preserve codes, scales, PW and KV. Fork X and N through the common physical wall \(T\), using X's KV prices where necessary. At every release choose

\[
\arg\min_{u,w'<w}\frac{C_u(w')-C_u(w)}
{B_u(w,t)-B_u(w',t)}.
\]

On identical forced calibration tokens measure

\[
L_i(a)=\sum_{t=j}^{T}
D_{\rm KL}(p^{8\mathrm{PW},4}_{it}\Vert p^a_{it}).
\]

Select the continuation on eight texts by paired mean loss. Freeze it and evaluate on eight independent texts. Three passes including the teacher at 1–3 minutes per text cost **0.8–2.4 GPU-h**, conditional on measured throughput. Time the first batch and enforce the three-hour ceiling.

Bootstrap paired texts for \(R=\sum L_i(\mathrm{selected})/\sum L_i(X)\). Advance if the 95% upper bound is below .97. Kill this switch if the lower bound exceeds .97. Otherwise unresolved.

A win justifies fitting A on measured continuations and testing its derivative against D. A loss retires this switch alone.

[ScaleBITS](https://arxiv.org/abs/2602.17698) already covers progressive weight allocation, and [Bertsekas](https://www.mit.edu/~dimitrib/Rollouts_Survey.pdf) supplies rollout search. The remaining claim is measurable recovery from irreversible recurrent errors when growing KV changes which future state cuts are necessary. A KL win alone establishes no answer gain.