# E-0147 p3 — cause analysis: why fixing later K3 payloads barely moves the distance to the reference (step-level x_t, |x_t|, y_t)
Basis: reading process/readings/E-0147-p2
Follows: next (the reading's first_step verbatim: check that p2's saved normal B, B_fix and common reference R probabilities share the same step keys for both draws; if so, compute the three quantities per existing window).
Already measured: E-0147 p2 (B-A paired TV -0.00048 / +0.00015, payload fixing <= 1e-4, plan-to-plan TV 0.06; 83% of steps have a differing K3 payload in B).
Grounding: none — closing cause analysis named by the reading (CPU, data in hand).
Analysis: x_t = TV(B_t,R_t) - TV(Bfix_t,R_t); y_t = TV(B_t,Bfix_t); |mean x| <= mean|x| <= mean y holds by the triangle inequality; which gap is large tells whether payload effects are small, cancel step by step, or move outputs without changing the distance to R.
Derivation: tvs1 (valid, not ready).
Prediction: none in number.
Stop if: step alignment or reference identity cannot be confirmed in the saved arrays -> record the data limit and stop.
Executor: sonnet. CPU only, <= 30 min. Do not search the filesystem: data in /SSD/actquant_rloop/E-0147/out/ (A_s0, A_s1, B_s0, B_s1, Bfix_s0, ...), code experiments/E-0147/code (ana147.py, ana147_main.py, run147.py).
Work: per draw and window: mean x_t, mean |x_t|, mean y_t; split by steps before / after the first payload difference (hashes) as the internal control; window bootstrap 95% CI.
Results (from the reading): a pattern repeated in both draws -> record it as the reason payload frequency failed to predict the order for this exchange; inconsistent or data missing -> cause open. Either way Eq. 8 stays (preset); no other exchange, head table or benchmark.
Write results/probes/p3.md (Korean, answer first) + update report.md. Commit only experiments/E-0147. Clean temp files.
