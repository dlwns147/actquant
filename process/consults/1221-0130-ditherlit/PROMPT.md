# Consult: is the quad state codec our own contribution? Prior work and mechanism
User (12-21, Korean): "Isn't quad worth calling our method? How does it differ from golden-ratio dither? What related dither research exists?"
The PI answers separately, blind to yours, then compares. Answer in Korean, plain terms. USE WEB SEARCH and open primary sources; give
real links; mark anything you could not open as unverified.
quad (E-0170_p1.md item 2): subtractive dither on 2-bit recurrent-state (GatedDeltaNet) writeback, regenerated (never stored) phase
d_t(i,j) = frac(t^2 phi + t psi(i,j)) - 1/2, psi = hash of (layer, head, i, j), t = encode count; decode subtracts d.
Results: E-0170_fin.md (quad vs iid subtractive vs nearest), E-0175_report.md (published Weyl 2609.39185 and plain SR = nearest level),
E-0170_replay.md (subtractive Weyl with linear phase diverged in forced replay). gemini_scout.md and review_codex.md: the origin.
Give:
1) Prior art, with links: subtractive / pseudo-random dither (Roberts 1962, Schuchman 1964, Gray & Stockham 1993, Wannamaker 2000,
   universal quantization Ziv 1985 / Zamir & Feder 1992, Agustsson & Theis 2020, shared-seed dither in federated learning), stochastic
   rounding in training and recurrent/feedback loops, dither inside feedback loops / sigma-delta / error feedback, low-discrepancy and
   second-order Weyl (frac(n^2 alpha)) dither or rounding, dither for KV-cache / SSM / linear-attention state quantization (2025-2026).
   Is there a paper that already uses subtractive dither on a re-encoded recurrent state, or a quadratic / time-varying-step phase?
2) Which parts of quad are new, which are known; what claim is defensible (and what is not) for a paper.
3) Mechanism: why would a quadratic phase beat (a) iid subtractive dither (+4.4 MATH, +6.0 Zebra) and (b) a linear-phase subtractive Weyl
   (diverged)? Check the PI-style argument in E-0180_plan.md (linear phase -> constant per-write re-encoding residual). Give the math and
   the cheapest test that would falsify it.
4) Is there a known cheaper or better-founded phase (e.g. R2 / Kronecker sequences, blue-noise, error diffusion) that keeps the property?
