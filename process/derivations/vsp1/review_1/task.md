# vsp1 — a state precision cost defined by the change in the probability of a correct final answer
Source: user G-87 (2026-12-18: the score need not be JSD; a better one from the modeling may be used); Codex consult process/consults/1218-2015 (facts/consult_1218-2015.md); goal G-80 (a state cost model better than GGA Eq. 8 / PACE / STEPQuant). Advances: G-80 — theory.
Question: for a decoder with quantized recurrent state, W4 weights and K3 KV fixed, what cost c_h(b_h) of giving head h width b_h follows from the change in P(correct answer by the cap), and when does it order equal-byte plans differently from GGA Eq. 8 (squared label-loss gradients, summed over heads)?
Points to settle, or to show wrong:
1. The exact starting identity (performance difference lemma on token histories) and what it needs when the quantized decoder is itself a function of the full history.
2. The expansion in the state rounding errors along the plan's own trajectory. Which part is first order (a signed mean error) and which second order (error covariance against curvature of the value). facts/ show that any early change redraws the downstream rounding errors (E-0152 p5: constant-free distance formula, 2.4% / 8.6%) and that the loss change of one swap does not repeat between documents: so the target is an expectation over redraws, and cross terms between heads must be kept or bounded, not assumed away.
3. What GGA Eq. 8 drops or replaces relative to this cost, and a condition checkable BEFORE any accuracy run under which the two order an equal-byte pair differently.
4. An estimator that does not need correct-answer rollouts for every head and width: its inputs, variance and cost; or a proof that none of the affordable ones identifies the sign.
5. Retrodiction: DG82 vs DW82 (facts/E-0128-p39.md, pooled +5.06 +- 2.15 points for the gradient-costed plan) while the JSD order is the reverse (facts/E-0128-p29-step4.md). Say whether the statement explains it; do not fit to it.
Two plausible answers and the action each warrants:
(a) a computable cost that departs from Eq. 8 in a pre-checkable case -> freeze it and test it against Eq. 8 on wide equal-byte plans by paired accuracy.
(b) to leading order the value cost is Eq. 8 up to a common factor, or the difference cannot be identified at affordable cost -> keep Eq. 8 as the cost and stop looking for a better state cost of this form.
Not allowed: head groups in state costs, 2-bit-base costs, stride-1 runs, benchmark items in calibration, a gradient cost presented as our own when it is GGA's with another label.
