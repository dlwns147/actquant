# E-0185 plan: head-level root cause of per-write state damage under HX1017+quad (consults 1221-1235-mechcost, 1221-1300-crossfield; review 1221-1545 D2)
Engine: br184q (HX1017+quad, fixed dither decode), E-0184 branch machinery; idle gs15 GPUs first, Slurm RTXPro6000 for overflow.
Histories: FRESH non-benchmark prompts (new batch, not batch-a), thinking + answer windows; decision points = exit (</think> / EOS) region and
first answer tokens (format object). E-0184 data used only to reject, never to fit.

Exp 0 (CPU + <0.5 GPU-h) runtime facts: distributions of a_t and b_t||k_t||^2 per head (is A_t = a_t(I-b k k^T) non-expanding?);
per write: residual E_t = decode(Q(S_t)) - S_t; its read-visible part E_t q_{t+1} (first consumer, verify update/read order in engine) vs
||E_t||; signed lag correlation of read-visible parts.
Exp 1 (5-7 GPU-h) CAUSE: at each branch point, for heads of one layer group at a time (all 24 layers covered, not only 10-14), remove from the
actual quad write residual, with EQUAL Frobenius energy: (V) the read-visible component (projection onto the subspace spanned by recent
queries, estimated causally from queries up to t only - write-time feasible) / (O) an orthogonal component / (R) a random direction; arms for
one write at the branch, and sustained over a 256-token window. Score: exit hazard and free-run no-stop at 4k tokens (thinking window),
format retention (answer window); KL/JS of next-token distribution only as mechanism read.
Prediction frozen before output (prereg): V-removal rescues more than O and R at equal energy, sustained > one write; if V == R the
read-visible account is rejected.
Exp 2 (3-4 GPU-h) all<subset: same fresh prompts and seeds, 2x2 {J=11,12,14} x {outside-J} exact/quant; at the first divergent token between
J-exact and all-exact: (a) swap the token only, (b) re-inject the outside-J signed error into all-exact, (c) sign-flipped error control.
Decides path-change vs signed-contribution vs multi-write interaction.
Exp 3 (later, only if Exp 1 passes) SOLUTION: (i) allocation by per-byte reduction of read-visible error (computed on calibration text,
benchmark-free) -> DP at 6,997,856 B; (ii) codec variant that spends the same bits preserving the causally estimated read subspace
(task-based quantisation). Accuracy (MATH, Zebra, cap 16,384) is the verdict only, vs HX1017+quad and published controls.
Stop rules: Exp 1 V not > R (CI) -> read-direction cause rejected, nonlinear branching becomes main line; no head-level property separates
-> layer-group interactions. Budget 16 GPU-h.
