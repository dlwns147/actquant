# E-0180 plan: subtractive golden-ratio (Weyl) dither vs quad (user 12-21 01:2x "황금비 디더에서 빼는 것도 실험 재봐")
Question: quad = subtractive dither + quadratic phase d_t = frac(t^2 phi + t psi) - 1/2. Golden-ratio dither (2609.39185) = non-subtractive,
linear phase u = {o(r,c,l) + t alpha}. E-0175: published Weyl = nearest level (MATH -11.2 vs quad). Which part matters: subtraction or phase?
Arm weylsd: published phase (E-0175 DM=5 offsets o, alpha = phi - 1), encode/decode exactly as quad (subtract on read): d = u - 1/2,
z = clamp(2 floor((y + 2d)/2) + 1, -3, 3), decode rf c clamp(z - 2d, -3, 3). Width-2 heads only, HX1017 widths, PW-S8, W4, K3 g128.
Prior evidence: E-0170 forced replay, subtractive Weyl with per-element random psi DIVERGED (rel. error 684 at t=255, 2e8 at 511).
Derivation (PI): with a linear phase, re-encoding a nearly unchanged state gives y + 2d_t = n + 2(d_t - d_{t-1}) + small, and
d_t - d_{t-1} = alpha mod 1 is the SAME every write, so every re-encode adds the same rounding residual: a constant bias per write that a
slow head (alpha_gate ~ 1) integrates -> drift. Quad's phase step (2t+1) phi + psi changes every write (itself a Weyl sequence), so the
residuals equidistribute and cancel; iid residuals cancel only as sqrt(N). Prediction (frozen): weylsd below quad on MATH by >= 10 pp,
at or below nearest, more caps; replay preflight shows growth like E-0170's weyl row.
Design: preflight = forced replay T=512 (E-0170 code, 4 traces) + engine stage/oracle check of the new mode; then PoC on 1 GPU:
E-0178 PoC 200 MATH (seed 162001) + 150 ZebraLogic items (fixed seed-0 draw from E-0173's 546), cap 16,384, seed 162001.
Reference rows: quad and nearest at HX1017 from E-0173 when item, seed, engine path and code sha match; else rerun quad on the same items.
Paired by item; report acc, cap share, finished accuracy, and required-field (Zebra "solution") retention. ~2-3 GPU-h on one gs15 GPU.
