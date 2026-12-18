# irl1 — state precision cost as recall information lost against the memory's own interference
Source: user G-90 (2026-12-18: cost modelling may come from any research field, not only quantization); candidate K3 of scouts/261218-2325-req-GKfT (facts/candidate_K3.md); gates: Codex REJECT strong, Claude PARK moderate; both rate the question valuable -> derivation. Advances: G-80 — theory.
Framing source: codex scouts/261218-2325-req-GKfT/gate_codex.md: "Can identifiable interference-conditioned recall loss outperform both a matched saturating distortion score and the linearized recall metric on fixed-byte plans?"

Setting (facts/request.md): per-head state S_t = a_t(I - b_t k_t k_t^T)S_{t-1} + b_t k_t v_t^T, read q_t^T S_t, gated and projected, summed over heads; fixed W4, K3 KV, GGA+PW codec; plans choose widths only, at equal bytes.

Objections the derivation must meet (gates, quoted):
1. Codex: "The stated logdet expression needs the signal and interference to be independent Gaussian components and the codec error to be independent of both, or equivalent conditional covariance identities. A deterministic replay does not supply these identities. For example, if n=-a(m+x), 0<a<1, the observed output is an invertible rescaling and true recall information is unchanged, yet the proposed score charges positive loss."
2. Codex: "Define desired writes independently of the read coefficient, derive the conditional Gaussian information using measured cross-covariances, and isolate interference conditioning from generic saturation with a comparator preserving the same distortion and saturation scale."
3. Claude: "If no head-width cell at 7 MB is in the large-noise regime, the full cost equals the linearised one by construction"; and any concave per-layer transform of an additive price (e.g. sum_l log(1+Eq8_l/kappa_l)) could reproduce a gain without the recall account.
4. Claude: the small-noise limit with cross-head covariance is rwe1 / C_w with a forward weight; only the saturating term is new.

Question: what is the correct information-loss cost of a width plan, and under which checkable condition does it order an equal-byte pair differently from (i) Eq. 8, (ii) its own linearization, (iii) a generic saturating transform of an additive distortion?
Settle, or show wrong:
1. A definition of the recalled target on natural text that does not use the read coefficient it is compared with and needs no benchmark. Is it identifiable from the recurrence, or does every split into signal and crosstalk need a convention? If it does, say which plan orders are invariant to the convention.
2. I(target; quantized read) with the true cross-covariances; invariance to invertible maps; its relation to the mean-squared readout error and to C_w.
3. Limits at small and large error, and when the cost is concave in a head's error. Does concavity survive that downstream layers are not optimal (Gaussian, rescaling-aware) decoders? If the fixed network cannot undo a rescaling, information is the wrong currency: say so and give the mismatched-decoder version.
4. The equal-byte exchange rule: when it favours concentrating damage in few heads, with the inequality in measurable quantities.
5. The cheapest records-only or forward-only check that decides whether any of the 21 locked 7 MB plans is in the regime where the terms differ, before any accuracy is read.
Two plausible answers and the action each warrants (neither or both may hold; say so):
(a) an identified cost gives a different equal-byte order from all three rivals in a pre-checkable regime -> run the regime check, freeze the score, judge it on the locked 7 MB pairs.
(b) the target is not identifiable on natural text, or a fixed downstream network makes information the wrong currency, or it reduces to a weighted C_w -> stop this line; Eq. 8 / C_w stay the costs and the reason is recorded.
Not allowed: head groups in state costs, 2-bit-base costs, stride-1 network runs, benchmark items in calibration, a known cost under a new name.
Framing differences: none (the question is Codex's; items 1-5 carry both gates' objections).
