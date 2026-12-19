# wlw1: how does the accumulated error of a repeatedly re-rounded recurrent state depend on its bit width?
Source: plan 1219-1539-G_80 step S1; user 12-19 "왜 모델링안하냐고". Advances: G-80, prediction.
Plan step: 1219-1539-G_80 S1
Framing source: codex process/plans/1219-1539-G_80/codex.md: "Does pricing repeated state quantization with a first-power width law improve prospective allocation predictions and free-generation accuracy over GGA Eq. 8 at equal memory?"

Eq. 8 lets a head's price fall 2.8-4.9-fold per added bit. The measured direction error of the running state falls 1.6-1.9-fold (facts/width_law.md). Settle, or show wrong:
1. The recurrence of the stored state under GGA+PW-S8 (facts/codec_reference.md): decay a, gated erase, one queue pair folded in per token, scales re-fitted every token. Derive the accumulated squared error with the signed covariance of successive roundings. When is it proportional to the step (small update against the step), when to the step squared? Name the quantity, measurable in one full-precision run, that decides it per head, and the crossover width.
2. The re-fitted scale: a scale change moves every grid point, so old codes are re-rounded even with no update. Does this restore the squared law, and when? Give the feedback term that makes the five heads of facts/E-0158-p1.md grow, and whether it is a divergence of the same price.
3. Own rounding against error fed in from other heads and the KV cache: which part of the measured flat slope could each explain, and the cheapest measurement that separates them.
4. From state error to the normalized, gated readout: sufficient conditions under which the width marginal of the output cost keeps the same exponent; a counterexample under phase locking (updates always below half a step are lost: the error then does not depend on this law).
5. The price C_h(b) and its constants. Decide between (i) one exponent for all heads, C_h(b) = C_h(4) 2^(4-b), and (ii) a per-head exponent from item 1; say what each needs and where they allocate differently. Use the actual metadata (2-bit heads carry more row factors) in the 3->4 against 4->6 exchange.
6. Against Eq. 8, the live readout error C_w, ops1 (crossing identity), drr1 (re-rounding residual) and lup1: what is new, or stop as `known`. Published quantized-recurrence or stochastic-rounding error analyses count as known results if they give this law with a width allocation.
7. Frozen numbers for the next step: the predicted error drop per bit for each regime, and the prediction that would refute the law.
Two plausible answers and the action each warrants (neither or both may hold; say so):
(a) the accumulated error follows the first-power law (or a per-head mix) under testable conditions and gives another allocation rule than Eq. 8 -> plan step S2 solves the equal-byte DP with it.
(b) the flat slope comes from fed-in error, scale motion or phase locking, or the rule equals Eq. 8 or C_w -> the law is retired as an allocator and a new plan is made.
Changes: the price in the equal-byte DP: (a) -> first-power price | (b) -> Eq. 8 stays; example: two heads of sensitivity 1 upgraded 3->4 against one head of sensitivity 4 upgraded 4->6, equal code bytes: the first-power price gains 2 against 3 (choose the wide one), the squared price 6 against 3.75 (choose the two narrow ones).
Constraints: no benchmark items or accuracy in the price; no head groups; no 2-bit-base cost; no stride-1 network runs; fixed W4, K3, menu {2,3,4,6,8}.
Framing differences: the PI adds items 2 and 3 (scale feedback, fed-in error), because E-0158 measured the first and the second is the most likely way the law is wrong.
