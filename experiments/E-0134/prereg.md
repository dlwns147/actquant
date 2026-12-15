# E-0134 — First test, batch 261215-1152-headroom K1: response-fitted compact GDN recurrence (freed state bytes -> K3 KV rows) at 96 MB (exploratory, no lock)
- Design route: scouts/261215-1152-headroom-cyp8 K1 (Codex PARK strong, Claude REJECT moderate; remaining objections about the test: packed eligibility, Plane / SPARE-PCA comparators with the same evictor) -> First test.
- Candidate: scouts/261215-1152-headroom-cyp8/candidates.md ## K1; gates: gate_codex.md / gate_claude.md (design lines carried below).
- Step 0 (feasibility, stop rule): fit the rank-r fixed-basis GDN recurrence (r chosen once so the state fits 96 MB with >= 1,500 more K3 slots than S30); verify it against the dense GDN recurrence on non-benchmark prefill (relative state error, rank r vs SPARE-PCA rank r); measure peak bytes of each state arm and the fixed-basis kernel's decode step time with the intended KV pool on one RTX PRO 6000. STOP if it cannot fit with >= 1,500 more K3 slots than S30, or the kernel cannot plausibly reach packed serving (>= 6,000 tok/s path).
- Step 1 (generation, only if step 0 passes): 120 dev MATH x 2 seeds, 96 MB, cap 16,384, finalize87, K3 KV + SnapKV-D fallback locked in every arm. Arms: S30 (incumbent), Plane (paper method if no release), SPARE-PCA rank r, fitted rank r.
- GO: fitted − max(SPARE-PCA, Plane) >= +3 with paired LB > 0 AND fitted − S30 >= +3 -> fresh-item confirmation + D1 contest.
- RETIRE: UB of fitted − max(S30, SPARE-PCA, Plane) < +3 -> no compact-state lever at 96 MB; S30 stays. If an existing compact codec beats S30 by >= 3, it (not fitted) becomes the D1 state option.
- BETWEEN: inconclusive; only extension = fresh 240 x 2 of the best two arms.
- Budget <= 8 GPU-h (both gates priced 4-11); no decode replay for scoring (D-108).
