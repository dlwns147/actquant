# lup1: does coherent rounding loss on the deployed write path give a state price that differs from Eq. 8 and from live readout error?
Source: batch 261218-2353-xr3j K1 (facts/candidate_K1.md), both gates REJECT the written price but rate the question strong / moderate (facts/gate_*_K1.md); user G-90. Advances: G-80, theory.
Framing source: codex scouts/261218-2353-xr3j/gate_codex.md: "Does replacing reference-trajectory residuals with residuals from each width's own deployed PW trajectory improve the selected plan over the best eligible per-head and replay selectors at equal bytes and offline cost?" and "Separate the coherence prediction from the adoption verdict".

Path (checked in our code, facts/pi_facts.md): per step the old state decays and erases, exactly one queued write (8 steps old, FP8) is added, and the old state is rounded with a scale refitted at that step; the readout uses queue + old state.

Settle, or show wrong:
1. Write the coherent price with its cross-step terms, e.g. E_seq[(sum_t <G_t, L_t>)^2] or its readout form, for rounding that is a deterministic function of the state. When do the cross terms have a sign fixed by the codec (a deadband: small same-sign increments lost again and again) and not zero on average? Give the condition in per-head statistics (increment size over cell size, decay, erase, scale refit). Use the accumulator-precision result (Sakr et al., arXiv:1901.06588) only where its conditions hold here.
2. Is this price a different object from the live gradient-weighted readout error C_w already measured in E-0154 (0.681 against Eq. 8 0.638, unresolved, the same nine of twelve large misorders)? C_w is computed on the realized quantized trajectory, so accumulation is in it. If the coherent price equals C_w, or is bounded by it, say so and stop (`known`).
3. If it differs: the kind of equal-byte exchange it orders opposite to both Eq. 8 and C_w, with a closed form from per-head statistics, not replay; what E-0075 (C-0158, cross-time covariance: held-out signs no better) and G-0165 (lost-update count, -14 points) already exclude.
4. The cheapest deciding check, on stored data first.
Two plausible answers and the action each warrants (neither or both may hold):
(a) a codec-fixed cross term exists, is not in C_w, and reverses a nameable exchange at 3-8 bit -> capture its statistics (about 0.5 GPU-h), freeze the plan order, score it.
(b) it is C_w or a covariance term already tested -> K1 is closed; local accumulated-error prices are closed as a class with the reason stated.
Constraints: no benchmark items in the cost; no head groups in state costs; no 2-bit-base cost; no stride-1 network runs; plan menu {2,3,4,6,8}; 7 MB plans need widths below 4 bit (all 768 heads at 4 bit plus queue already exceed 7 MB). Gradient costs are rivals (DEC-1217-d): if the price needs G, say what part of the ordering does not come from G.
Framing differences: the PI adds item 2 (the comparison with C_w) because C_w is the strongest measured rival on the same trajectory.
