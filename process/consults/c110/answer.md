I would minimize **cumulative predictive KL over a finite continuation**, using a score that preserves cancellation between KV and recurrent errors and measures how recurrent errors build up after a downgrade.

**1. Score**

For a reference continuation, let \(p_t\) be the prediction with exact KV and recurrent state and \(z_t\) its logits. Force every replay to consume the same tokens. For plan \(a\), use
\[
R(a)=\frac12\,\mathbb E\sum_{t=1}^{H}
\widehat{\delta z}_t(a)^\top
[\operatorname{diag}(p_t)-p_tp_t^\top]
\widehat{\delta z}_t(a),\qquad
\widehat{\delta z}_t(a)=\sum_g d_{g,t}(a_g).
\]
Here \(a_g\) is the complete width trajectory of group \(g\). For KV and ordinary recurrent heads, estimate \(d_{g,t}\) with the exact-path linear response to quantization errors, including the conversion of already stored values at switches. For the 58 suspect heads, use closed-loop logit differences from replaying blocks of heads with the proposed width trajectory. Calibrate those responses through 8,192 tokens so late recurrent damage enters the score.

The Fisher quadratic is the local expansion of predictive KL. Responses must be approximately additive across groups, and logit perturbations must stay small enough for that expansion. Closed-loop replay relaxes the linearity assumption *within* suspect blocks. The new terms are signed cross-products across writes and between KV and state, plus the measured evolution of recurrent error under feedback. Both come from the error model. The horizon comes from the intended workload.

**2. Search**

Use a beam over switch times and width vectors. Start at the highest feasible widths and allow simultaneous downgrades, including direct jumps. At each candidate switch, check actual bytes, including scale metadata and conversion workspace. Include capacity boundaries as switch candidates so a growing cache cannot overflow between search points. Prune any prefix whose future cannot fit even at minimum widths. Keep diverse survivors across KV/state byte splits, then rescore the finalists by closed-loop replay on separate development texts.

Cache signed Fisher projections of each group’s response. Sum them before squaring. Stabilize the estimate with a convex mixture of the projected joint quadratic and its block-diagonal counterpart. Tie recurrent trajectories within a small number of blocks formed on calibration texts using layer and measured response growth. Keep suspect heads in their own blocks. Fit one shrinkage weight by text-level cross-validation, holding all draws and switch times for a text together. This avoids estimating a free 768-head covariance from 192 dependent observations.

**3. Kill test**

Freeze the blocks, shrinkage rule, and beam settings. At 60 MB, replay four prespecified comparisons on 16 fresh long-prompt texts: the selected plan against a matched G-selected plan, KV-only lowering, and two nearby feasible alternatives that trade KV bytes for recurrent bytes. Use identical forced continuations through 8,192 tokens. Kill the proposal if it gets fewer than three of four mean-KL orderings right, or if its selected plan fails to cut cumulative KL against KV-only by at least 10%, or loses to KV-only on more than four texts. Use exact predictive KL for these checks. The last two thresholds require a gain large enough and consistent enough to justify an accuracy run.

If it passes, run one paired accuracy comparison at 60 MB and 8,192 tokens on the 634 items against KV-only lowering. Prespecify overall paired accuracy as primary and report the paired result on the 198 long-prompt puzzles as the diagnostic. Freeze the policy before seeing item outcomes.

**4. Strongest reason it may give nothing**

The useful frontier may already be KV-only at 60 MB. Keeping recurrent state precise may matter more on the long-prompt puzzles than any feasible KV improvement, and the exact-state lead may require bytes the budget cannot supply. A better KL model could then select the existing policy, or buy lower average KL on ordinary tokens with zero additional puzzles solved.