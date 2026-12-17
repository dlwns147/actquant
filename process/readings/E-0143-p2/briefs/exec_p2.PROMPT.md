# E-0143 p2 — windowed transition-product bound for stb1 (review_3's cheapest check; decides stop vs continue)
Basis: review process/derivations/stb1/review_3.md (verdict valid; predictive not ready; open[0] cheapest_check: "compute rho_w = ||Phi_{t+w,t}||_2 over windows w = 64-512 for L21 h1/h29 and recompute K_T"). Read review_3.md section 4 and its proof_review block, and process/derivations/stb1/derivation.md steps 1, 9 and 14 (the K_T definition, threshold sqrt(99)).
Follows: E-0143 p1 (results/probes/p5.md, stage 1 captures via code/run143.sh 1).
Differs from p1: no new replay statistics; the transition operators A_t of the GDN recurrence on the same captured inputs, multiplied over windows, instead of the scalar bound ||A_t|| <= a_t.
Already measured: E-0143 p1 (results/probes/p5.md, report.md): no feature region below lambda_4096; R_T 1.23-1.45; rival bound 486-1,362x; stb1 rev_2 needs a 49-137x tighter K_T (K_T >= 485 fitted).
Grounding: none — the cheapest check named by the proof review of the derivation stb1 (user D-138: experiments the modeling needs).
Analysis: K_T built from ||A_t||_2 <= a_t with alpha ~ 0.99999 gives G_T ~ T and ignores the erase contraction beta(2-beta)||k^T X||^2. A windowed product bound ||A_{t+w}...A_{t+1}||_2 <= rho_w gives G ~ w/(1-rho_w). Sign information can change a cell only if 9 < K_T <= sqrt(99).
Derivation: stb1 (steps 1, 9, 14; review_3 open[0]).
Prediction: for at least one of the 6 cells (L21 h1/h29 x widths 2/3/4) at T = 4,096 the windowed K_T falls to <= sqrt(99) for some w in 64-512 (review_3's reopening case).
Stop if: K_T > sqrt(99) for all 6 cells and all w in {64,128,256,512} -> report "windowed bound still too loose: STB-1 stops"; nothing more.
HELD-OUT RULE: never replay, record or look at heads (19,14), (19,15), (22,16), (22,17).
Executor: sonnet. CPU preferred (regenerate captures with code/run143.sh 1 if needed: GPU 3 or 6 only, check `nvidia-smi --query-compute-apps` first, no co-location), <= 1 GPU-h.
Setup check: on the first 64 tokens, the explicit product of A_t applied to a random vector equals the recurrence run with J = 0 (relative error < 1e-5).
Work:
 1. For L21 h1/h29, the trace 0 inputs (keys, a_t, beta_t) to 4,096: per window w in {64,128,256,512}, sliding with stride w/2, rho_w = max over windows of ||Phi_{t+w,t}||_2 (power iteration or exact SVD on the 128x128 / head-dim operator); also the median.
 2. Recompute K_T as review_3 defines it with G ~ w/(1-rho_w) (state the exact formula used, from derivation step 14) for each cell (widths 2/3/4 enter through J_max and s_min fitted in p1 — reuse results/p5_cells.npz), and compare with 9 and sqrt(99) = 9.95.
 3. Per cell: K_T table over w; which cells (if any) fall into (9, sqrt(99)] or below 9.
Write results/probes/p6.md (Korean) + report.md p2 section; answer first; differs/same vs the prediction. Commit only experiments/E-0143. Clean temp files.
