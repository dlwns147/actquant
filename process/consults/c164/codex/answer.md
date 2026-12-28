## 1. Root cause

My hypothesis is that quantization changes the persistence of previously written associations, suppressing obsolete reasoning paths in maths but corrupting still-needed bindings in puzzles, with the sign determined by **what the head carries**.

\[
\delta r_{h,t}=q_{h,t}^{\top}\sum_{s\le t}
\left(\prod_{j=s+1}^{t} A_{h,j}\right)e_{h,s},
\qquad
\Delta J=\mathbb E[R_{\rm cut}-R_{\rm keep}].
\]

Here \(A\) propagates stored-state errors, \(e\) is writeback error, and \(R\) indicates a correct answer before the wall. The same read perturbation can remove a distractor or a necessary fact. The fork gives +37/−49 points. Refute the mechanism if randomized cuts affecting obsolete versus required associations equally yield the same signed effects.

## 2. Method — learn the value of advancing a cut

Optimize an irreversible schedule of individual head-width transitions:

\[
\max_\pi P_\pi(\text{correct answer by }T),\quad
S(b_t)+tK(k_t)+W\le B,\quad
(b_{t+1},k_{t+1})\le(b_t,k_t).
\]

The contribution is **pricing an interval of low-precision exposure by exchanging it against an interval of KV precision**.

Compare two feasible schedules from the same prefix. Advance a state cut from \(v\) to \(u\), postponing the KV cuts its bytes replace. At \(v\) bring both schedules to identical widths. Continue both freely to the same wall. Their paired reward difference measures the lasting consequence of *when* those bytes were borrowed, including effects after the widths reunite. Also compare advancing into unused slack.

Generate solvable arithmetic and constraint problems with known answers, varying required retention and superseded intermediate results independently. Randomize balanced complementary masks of individual head transitions across paired schedules. Each rollout informs hundreds of coefficients. Fit a regularized signed response surface over head, transition, start, duration and task kind from paired reward differences, selecting complexity by held-out problem families. Use shared sampling randomness and reuse prefixes. No token gradients or benchmark fitting.

Offline, optimize the fitted interval exchanges under the exact byte constraints, validating complete schedules by fresh rollouts. Runtime executes a task-conditioned table of cut times, including profitable cuts before pressure. Retain X’s codec and PW. No individual-text adaptation initially.

- **Separate carriers:** advance beneficial heads and reserve harmful ones.
- **Same carriers, opposite signs:** learn separate task schedules.
- **Only the combined mask works:** estimate whole-plan timing contrasts directly, abandoning additive head attribution.
- **HX fails dynamically:** learn from timed interventions exclusively.

Static widths cannot exchange exposure intervals. KV alone lacks the recurrent writeback history that survives reunion.

## 3. Nearest work

[GGA/PW](https://arxiv.org/abs/2610.39931) allocates state precision by prediction sensitivity. [PM-KVQ](https://arxiv.org/abs/2505.18610) progressively lowers KV. [Joint KV/state quantization](https://arxiv.org/abs/2611.38968) studies the shared allocation. None estimates signed, matched-endpoint temporal exchanges using verified answers.

## 4. Cheapest kill test

Cap at three GPU-hours. On generated problems, fork cached prefixes into early versus 1,024-token-delayed identical state cuts, then reunite widths. Use the running fork’s diagnostic partition, independently generated calibration examples and paired decoding. Predict maths +10 points, puzzles −12. Kill timing as the main contribution if the upper 95% bound on the task contrast is below 8 points. An underpowered result remains inconclusive.

Then freeze schedules and compare paired accuracy against X at .50, all lengths, reporting wrong completed answers separately.

## 5. Forecast

**+2 / +4 / +5 points at 4K / 8K / 16K. Confidence 35%.** These assume recovering approximately 6/11/15% of X’s roughly 35% failures, discounted heavily from the selected late fork. The weakest point is whether affordable paired rollouts can identify transferable head effects before the deployment wall.