## 1. Root cause

**Hypothesis — quantization corrupts two distinct associative reads.** One retrieves bindings needed for deduction, the other retrieves literal strings needed for transcription.

With fixed inputs, write the recurrent update and read as

\[
M_t=Q_b(A_tM_{t-1}+E_t),\quad o_t=M_t^\top q_t,
\qquad A_t=\alpha_t(I-\beta_t k_tk_t^\top).
\]

For differential codec residual \(\epsilon_i\), the read error is

\[
\delta o_t=\sum_{i\le t}\epsilon_i^\top
(A_t\cdots A_{i+1})^\top q_t.
\]

Repeated writes accumulate projected errors even when mean retention is corrected. A query distinguishing houses, attributes or literal keys can consequently lose its logit margin. Free generation then feeds uncertain deductions back into subsequent writes.

W appears to damage literal recall disproportionately. V also damages binding retrieval. X averages squared perturbations across mostly irrelevant tokens and discards whether the preferred continuation loses probability. Neither half-life nor mean distortion identifies this distinction.

## 2. Score — lost predictive commitment

Use the original model’s existing calibration continuations, teacher-forced after token 2,048. Construct two position sets automatically from generated puzzle prompts and continuations:

- \(B\): occurrences of house/clue numbers and enumerated attribute values during reasoning.
- \(L\): tokens of prompt-specified output keys during serialization, including whitespace and capitalization.

No solution, grading or correctness filtering.

Let \(p_t\) denote the uncut distribution, \(p_t^{hb}\) the distribution after lowering unit \(h\) alone to \(b\), retaining deployed PW and correction. Define

\[
a_t=\arg\max_jp_t(j),\qquad
R_g(h,b)=
\mathbb E_{\rm text}
\frac{\sum_{t\in g}[p_t(a_t)-p_t^{hb}(a_t)]_+}{|g|}.
\]

Average over texts containing the relevant positions. Score individual K and V heads identically through their induced logits.

Maintain two cumulative risks \(T_g=\sum_hR_g(h,b_h)\). Whenever memory fills, choose the individual downgrade minimizing

\[
\frac{\max_g\{T_g+\Delta R_g\}-\max_gT_g}
{\text{bytes released now}}.
\]

This protects whichever read is currently most compromised without fitted mixing weights. KV savings grow with length. State savings remain fixed.

## 3. Decisive test

Within two GPU-hours, replay the seven existing joint cuts on identical calibration continuations. Compute **actual joint** \(R_B,R_L\), retaining tokenwise logits. Compare first 95 against subsequent 1,953 reasoning tokens and inspect serialization separately.

Forecast:

\[
R_B(A,W,D3)<R_B(V,D2,F,C),
\]

with W showing disproportionately high \(R_L/R_B\). Predict at least twice the binding damage for V versus W despite comparable X prices.

**Kill if binding AUROC ≤ 0.83** across the twelve harmful–harmless comparisons. Separately reject the transcription explanation if W shows no excess literal damage over A. Joint separation still requires subsequent validation of individual-head additivity.

## 4. Maths

Treat reduced re-checking as a possible incidental benefit. Assign no reward for shortening, closing or forgetting. Report it independently.

## 5. Novelty

[GGA+PW](https://arxiv.org/abs/2610.39931), [PM-KVQ](https://arxiv.org/abs/2505.18610), and [joint hybrid quantization](https://arxiv.org/abs/2611.38968) are nearest. The proposed contribution is allocating competing memories against separate accumulated failures of associative reads. Novelty and effectiveness remain unconfirmed.