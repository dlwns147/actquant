# E-0132 p1 — First test K2 (jointwin): eviction-priced lookup on the existing DP archive
Read experiments/E-0132/prereg.md; scouts/261215-0852-jointwin/candidates.md (## K2), gate_codex.md and gate_claude.md (K2 lines); experiments/E-0128/report.md "probe p3b" and "probe p3h" (archive, costs_v1.npz, DP code dp128 / lookup128, picks, accuracy rows).
1. Step 1 (CPU): implement the candidate's length-integrated price on the v1 front (output lengths from the E-0121 p1d / p3h dev rows per cap; eviction = tokens beyond the plan's capacity at that cap; quality loss per evicted/forced token from the candidate's definition or the closest measured proxy, stated). Report the pick per cap and its distance from K3-S20, K3-S30, PK432-S20 and the p3h pick.
2. Apply settle / go exactly as the prereg says. If go: Step 2 on gs15 GPU 1 or 4 only (fresh-free check), <= 2 GPU-h, D-108 no decode replay.
3. Korean report.md with the decision row and a `finding:` line. Work through all steps; no questions.
