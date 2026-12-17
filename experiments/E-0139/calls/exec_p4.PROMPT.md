# E-0139 p4 — srp1's one decision-relevant unknown: sign of the same-2K-adjoint re-injection swap contrast for L21 h1/h29 at 4/6 bits
Basis: review process/notes/1218-replayratio/note.md (Codex analysis note; `unknown` + `cheapest_check` verbatim below), after srp1 review_3 (valid, predictive not ready).
Follows: note cheapest_check: "The sufficient statistic is the signed contrast of the four weighted innovation sums on the existing p4 E cuts. A resolved negative contrast would select h1 for 6 bits and qualify the fixed swap for testing under the stated rule. A positive contrast retains the Eq. 8 choice, and a tie or unresolved sign does not qualify. The stored summaries cannot compute this contrast."
Differs from p1-p3: widths 4 and 6 (not 2-3), the same 2K adjoint weights and cuts as E-0138 p2 arm E, two heads only; GPU replay needed (the stored summaries cannot give it).
Already measured: results/probes/p1.md (replay vs one-step at widths 2-3), p2.md (layer 21 cross terms), p3.md (A6 ratio check; 4 diverging heads) — none gives the adjoint-weighted 4/6-bit innovation sums.
Grounding: none — a single obligation of the reviewed derivation srp1 named by the analysis note.
Analysis: srp1's replay price changes a width decision only if G29^R - G1^R (same 2K adjoint, E cuts) has the opposite sign to Eq. 8's contrast; Eq. 8 and srp1's conditional prediction both give h29 the sixth bit.
Derivation: srp1 (replay price), A6.
Prediction: contrast positive (Eq. 8's choice retained), as both models predict; a resolved negative sign would be the first plan-level divergence.
Stop if: always stop after the four sums and their contrast with a trace-clustered interval.
Executor: sonnet. <= 1 GPU-h on gs15, one GPU (check `nvidia-smi --query-compute-apps` first; no co-location).
Setup check: with width 16 the innovation sums are ~0 and the replay reproduces the reference state (ref vs ref = 0).
Work:
 1. E-0138 p2 arm E cuts (237 (trace, t0) cuts, /SSD/actquant_rloop/E-0138/p2_E_h2048.pt) and its 2K adjoint weights; if the adjoints were not saved, recompute them on the same cuts (state it).
 2. For L21 h1 and h29, widths 4 and 6: exact GGA+PW codec replay (with PW queue) from each cut; weighted innovation sums R_hb = sum_t ||adjoint-weighted (stored - exact)||^2 incl. signed temporal cross terms as defined in note section 1 (also report V, U, C^W per cell for A6).
 3. Contrast G29^R - G1^R = (R_h29,4 - R_h29,6) - (R_h1,4 - R_h1,6); trace-clustered 95% interval; Eq. 8's contrast on the same cuts beside it.
Write results/probes/p4.md (Korean) + report.md section; answer first; differs/same. Commit. Clean temp files.
