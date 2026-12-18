# rwe1 — benchmark-free state precision cost: sensitivity-weighted readout error accumulated over repeated quantized writes
Source: user G-89 (2026-12-18: accuracy as the cost target is too benchmark-dependent; the cost is benchmark-free, accuracy the verdict); PI-Codex discussion, facts/codex_discussion_4.md and _5.md. Goal G-80 (state cost model better than GGA Eq. 8 / STEPQuant / GGA+PW). Advances: G-80 — theory.
Framing source: codex process/consults/1218-2015/answer_5.md: "Specify read-before-write and PW propagation, the 2-, 3-, and 4-bit residual cases, and a cheaper shared-trace forecast."

Target (agreed): C_w(b) = mean over a generic 16K stream, summed over layers, of (g_{l,t}^T delta_{l,t}(b))^2. delta = signed change from the fp32-state reference of the layer's gated, projected recurrent output, summed over heads before squaring; g = gradient of the generic-text next-token loss at that output on the fp32-state trajectory. Control: C(b), the same with ||delta||^2.

Question: from the actual GGA+PW write path, with W4 and K3 KV fixed, what is C_w(b) as a function of the widths; which part does GGA Eq. 8 (snapshot residual squared x squared-gradient weight, summed over heads) leave out; and under which condition, checkable before any accuracy run, do the two order an equal-byte pair of plans differently?
Settle, or show wrong:
1. The exact propagation to delta: read-before-write order, PW queue timing, the forget gate and the gated readout.
2. The expansion of the square: cross terms between writes at different times, between heads of a layer, and (dropped by the target) between layers. When are they negligible, when do they dominate?
3. The write residual that depends on the incoming error: Q_b(u+e) - Q_b(u) - e. NOTE: earlier/csx1.md already defines this finite difference (its f_t) and its reviews ended in PARK: the E-0148 records do not identify it, and there were 0 lockable 7 MB disagreements. Do not rederive it. Say whether the new target C_w makes it identifiable or unnecessary, or whether the same obstacle returns; if it returns, derive the cost without it and say what is lost.
4. A forecast of C_w cheaper than replaying every plan: inputs (shared fp32 trace, sparse codec probes), cost, error. If none, say so: C_w is then a measurement used to rerank plans, not a model.
5. Size and sign: does the statement say which way Eq. 8 errs among plans near 7 MB (Eq. 8 sums 5.1-6.4, accuracy 28-56 %) and for D82 vs DG82 at 9 MB (Eq. 8 prefers D82; accuracy DG82)? A retrodiction; do not fit to accuracy.
Two plausible answers and the action each warrants (neither or both may hold; say so):
(a) the accumulated cross terms change the order of equal-byte plans in a pre-checkable case -> freeze the C_w forecast, test it on the archived 7 MB plans against 2K and 16K Eq. 8, clean-snapshot propagation and the long-memory width rule.
(b) C_w equals Eq. 8 up to a common factor to leading order, or its difference is below what the archive can resolve -> keep Eq. 8 as the cost and drop this target.
Known limits to keep in view: a local (first-order) sensitivity misses cross-layer and free-running feedback; STEPQuant Proposition 1 / Appendix A already derives the conditional recurrence (cite, do not claim).
Not allowed: head groups in state costs, 2-bit-base costs, stride-1 runs, benchmark items in calibration, GGA's cost relabelled as ours.

## Revision 1 (2026-12-18)
`reviewed.md` is the version reviewed, `review.md` its review (verdict gap at step 4). Same question, same target. Answer each of its points and open assumptions first, then give the whole revised derivation. The review's points in short:
(a) Eq. 8 uses the full-sequence gradient, C_w the token-local one: define both; future-token paths are then something C_w omits, and a rank reversal may come from that omission.
(b) The live-error bound needs a live replay of the same plan: limit the claim to clamped C_w, or state a transfer assumption over plans and how held-out plans test it.
(c) sqrt(C_A) - sqrt(C_B) > eps_A + eps_B is a weaker sufficient condition than the margin used.
(d) earlier/cak1.md steps 4, 5 and 8 already hold the cross terms and the margin rule: cite them and say what remains new.
(e) Drop the sparse probe or give its sample size.
(f) The archive test (facts/E-0153-p3.md: only a gain of about +0.26 Spearman is detectable) needs an `unresolved` outcome.
The review also notes that under clamping one all-heads replay per width fills the table. Check this, do not assume it.
