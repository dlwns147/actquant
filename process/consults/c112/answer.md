**1. Why the rankings reverse**

I7 improves average predictive fidelity under fixed prefixes. An exact answer can depend on a few decisions whose margins move in the wrong direction even as that average improves. The old-content intervention makes selective forgetting my leading explanation. HX suppresses some persistent content that competes with a timely answer and retains other content that supports exact copying and structure. The head swaps suggest that which content survives matters more than the total amount forgotten. On unseen fixed prefixes, I predict that HX’s old-content law improves the odds of valid continuations against matched corruptions, including late copy and syntax decisions after an imposed transition out of thinking.

The strongest alternative is that most of the gap comes from trajectory selection and time budget. I7 spends longer thinking or reaches less favorable reasoning prefixes, and the transcription errors occur disproportionately on those prefixes. This predicts a much smaller HX advantage when both plans receive the same reasoning prefix, answer cue, and remaining budget. The older interventions establish a causal role for old-content decay on that pair, while leaving its point of action open.

**2. Score expected loss of sequence utility**

Use independent, automatically checkable calibration tasks that exercise long-range retrieval, exact literals, structured output, and reasoning. Give a completed trajectory utility \(U\) according to its semantic and output contract at the available horizon. Allow multiple valid continuations. Use the deployed policy if differentiable, or a smooth approximation to its decisions for greedy decoding. Score a plan by the signed loss \(J(0)-J(r)\), where \(J(r)=\mathbb E_{\pi_r}U\) and \(r\) denotes injected implementation residuals.

For a sampled reference prefix \(h_t\), let \(Q_t(h_t,a)\) be expected terminal utility after action \(a\) under the reference continuation policy, and let \(V_t=\sum_a\pi_0(a|h_t)Q_t(h_t,a)\). Differentiating the trajectory probability gives

\[
\delta J=\mathbb E_{\pi_0}\sum_{t,a}
\pi_0(a|h_t)[Q_t(h_t,a)-V_t(h_t)]\,\delta z_{t,a},
\]

for softmax logits \(z\) at unit temperature. Thus tokens carry weight when plausible alternatives differ in downstream utility. Copying a key, emitting a delimiter, taking a reasoning step, and continuing or committing can all matter. A shift toward a better action contributes a signed gain at first order. A self-label log-likelihood score averages its first-order term to zero and gives Fisher weighting at second order.

Backpropagate these utility weights through the fixed-prefix computation to every state write and cache storage event. Write \(r=\mu+\epsilon\), with conditional mean \(\mu\) and centered noise of covariance \(\Sigma\). For a state update with old contribution \(O=S(I-bkk^\top)\) and write \(W=bvk^\top\), use the corrected mean law, starting from \(-aO-cW\) before the weak-write correction. At a cache write or demotion, inject the key and value changes once and propagate them through every subsequent read. With \(g=\nabla_r J\) and \(H=\nabla_r^2J\), the local expected loss is

\[
-g^\top\mu-\tfrac12\mu^\top H\mu-\tfrac12\operatorname{tr}(H\Sigma).
\]

The Hessian includes changes to future prefix probabilities as well as nonlinear logit responses. Centered noise enters at second order, including correlations across writes and groups. Coherent biases combine with their signs at first order. Cross terms at second order couple heads, writes, and KV. Large accumulated decay calls for replaying the mean law at full strength and linearizing around that operating point for the noise.

Estimate continuation values offline with reference rollouts or controlled branches and reuse them in replay. First-order contractions summed over storage events give per-head-per-width and per-block prices at a common operating point. Diagonal curvature corrections are usable if measured interactions are small. Otherwise reprice around candidate allocations or retain important pair terms. Optimize under one byte constraint, with prices conditioned on prefix length and remaining horizon. For a midstream change, start from the actual stored state and cache and include conversion residuals. Increasing precision cannot recover discarded content.

**3. Nearest published idea**

Becker and Rannacher’s dual-weighted residual method is the closest numerical analogue. It propagates the derivative of a chosen quantity of interest backward to weight local residuals. Here the quantity of interest is expected terminal utility. [Goal-oriented error estimation](https://mesh-adaptation.github.io/docs/goalie/2-goal-oriented-error-estimation.html)

**4. Fixed-text falsification**

Freeze independent calibration prefixes and matched valid and invalid next actions or short branches with known consequences. Include late copy and syntax probes under an identical answer cue, plus decisions where continuing or committing has a known consequence. Prespecify the mixture and measure the paired change in utility-weighted action probability by teacher forcing. Compare HX and I7, then replay both with only their old-content mean laws and identical KV. The prediction is an HX advantage on the full mixture and a positive old-law advantage on the forced-answer probes. A confidently reversed full-plan ranking refutes the proposed fixed-text score on that panel. A tightly bounded near-zero or reversed old-law effect on forced-answer probes undercuts the direct answer-protection mechanism and favors the trajectory explanation. Compare adjoint predictions with replayed changes on the same probes to distinguish a bad utility proxy from a failed local approximation.