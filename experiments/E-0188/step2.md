# E-0188 step 2 — do the write-time corrections win at EQUAL bytes?

Stage 1 (results/stage1.json): write-time Omega_bar-QERA rank 8 recovers 0.89 (T) / 0.85 (S) of full-residual removal, equal to the oracle, but it stores rank-8 factors (2 r (K+V) numbers per head per write cycle) and removes ~81 % of residual energy: it is extra information, not free. The static value-side 8-bit sidecar (L_c, m = 4) recovers 0.29 / 0.23 of F for 512 B per head (0.3 % of energy). Scaled causal V 0.43 / 0.36. Removing along the current query hurts (-0.9 / -1.5 F).

Question: at exactly 6,997,856 B, does spending bytes on (a) a low-rank QERA correction or (b) the value-side sidecar beat spending the same bytes on state width (HX1017's own allocator / exact-budget DP), and does either add to Q9?

Design (forced window, same 8 T + 8 S held-out histories, same scorer conventions, KL vs EX):
- Byte ledger first: exact stored bytes per head for QERA rank r in {1, 2, 4} with fp8 factors + scales (the correction is recomputed every write and stored as factors: confirm whether factors persist across writes or only the latest D; if D must persist as state, its bytes count every step), sidecar m in {2, 4} at 8 bit.
- Arms, all at 6,997,856 B: HX1017 (incumbent); QERA-r funded (widths reduced by the exact-budget DP to pay the factor bytes; heads equipped chosen by the same DP with the measured stage-1 per-head gain as the price); sidecar-m funded likewise; width-only re-allocation with the same DP (control: the bytes spent as width); unfunded versions as diagnostics.
- If Q9 passes stage-2 accuracy, repeat the best funded arm on the Q9 base (Q9 commits only every 9 writes, so a per-commit correction costs 1/9 of the per-write compute).
- Compute: QERA per write needs an eigensolve per head; report ops and a kernel estimate; sidecar is ~6 % extra per head.
- Pass: funded arm minus HX1017 > 0 with CI excluding 0 in both strata AND funded arm minus width-only control > 0 in both strata.
- Kill: funded arms <= width-only control in either stratum -> the stage-1 gains are bought bytes, not a better use of them.

Cost: ~16 histories x ~10 arms, ~4 GPU-h at the measured 1.8 s/step.
