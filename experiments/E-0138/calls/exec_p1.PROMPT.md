# E-0138 p1 — First test: how should GDN state heads be priced for long reasoning? (batch 261217-2304-req-h15F K1 + K2)
Basis: review scouts/261217-2304-req-h15F/gate_codex.md
Follows: both gates' design lines (gate_codex.md, gate_claude.md): every rival they named is a control arm.
Analysis: Derivation lht1 (valid, review_1) gives the long-horizon state cost C_T = 1/2 E||sum_s G_{t,s} xi_s||^2; Eq. 8 on
2x2048 WikiText is the same object truncated at 2048 with a diagonal square, so it under-prices heads whose error lifetime
exceeds 2K (p72/p76: plans separate from the 1-2K bin, gap grows to 16K). The published remedy arXiv:2612.12939 (corrected
2K Fisher with c(tau_h, W)^2) and the plain long-horizon Eq. 8 (same adjoint on 16K traces) both predict a win over 2K Eq. 8;
the one unknown here is whether either long-horizon price changes held-out accuracy at equal state bytes, and whether the
cap-probability price (K2) is estimable at all (gate: ~10-17 cap events for 3,840 signed prices).
Derivation: lht1 A2 (review_1 scope: quadratic score not certified for layers 0-6 under K3 on 16K traces nor heads saturated
at 2-3 bit; report the cast-only floor per layer with every price).
Stop if: stage 0 (K2 smoke) projects > 4 GPU-h or split-half Spearman of K2 prices < 0.5 -> drop arm D, keep A-C; stage 1
(prices) - if arms B and C give the same 4.45-bit plan as A on >= 95% of heads -> stop before accuracy (no contrast).
Executor: sonnet. Budget <= 8 GPU-h over gs15 lanes (never GPUs 3, 6). Setup check before any grid (PROCESS executor rule):
measured path = judged path (W4 AWQ, K3 KV, GGA + PW state codec, decode cadence), ref vs ref = 0, no-op ~ 0, signal > 2 SE,
wall clock stated; failure ends the call.
Arms (all at 4.45 bits/value = 6,998,368 state bytes, K3, menu {2,3,4,6,8}, same head DP code results/p69 mkp69dp.py or p76
mkp76dp.py):
 A. Eq. 8 on WikiText 2x2048 (E-0118 calib118.py) = DB7 (existing plan; reproduce its cost matrix, rank corr > 0.99).
 B. A x c(tau_h, W)^2 correction of arXiv:2612.12939 (§3.3 Eqs. 7-9: read the passage; tau_h from its stated estimator).
 C. Eq. 8 (same adjoint, calib118 copy) on the 24 non-bench DeepScaleR 16K reference traces (gs15 E-0128 p76/c24_traces.json);
    chunk the adjoint across segments carrying the state gradient (no shorter window). Also keep lag-resolved totals if cheap.
 D. (if stage 0 passes) K2: cap-probability prices, one score-function adjoint per trace (scouts/.../codex.md, candidate 1).
 Reference only: HG7 (dev plan) and H7.
Stage 0: K2 timing + reliability smoke on 8 traces (split-half Spearman of prices). Stage 1: prices + plans; head-level
diffs vs A by layer band; Spearman of each price with p76's 192 measured long-trace head costs (layers 0-5).
Stage 2: accuracy on development items (MATH p12 dev fresh120, K3, seeds 6-9 via code/p52acc.sh + p52/accjobs.txt of E-0128),
paired per item vs A; cap-hit rate and wrong completions per arm, split by reference output length (< 4K, 4-8K, >= 8K).
Results, decided now: GO = C or B beats A by > 2 SE overall and is not worse on short-output items (then a confirmatory prereg
on untouched items, B vs C as the contrast); RETIRE = neither B nor C beats A by > 1 SE; IN BETWEEN = stop with the finding line.
Write results/probes/p1.md (Korean) + report.md; answer first; differs/same per comparison. Commit.
