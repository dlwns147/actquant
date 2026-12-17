# stb1 revision 2 (round 2 of 3; after review_2 gap and measurement STB-M1)
rev_2/review_2.md (fresh Claude): gap (step 13 proof gap; all 24 cells undecided, no fitted constants). Your obligation STB-M1 ran as E-0143 p1
(rev_2/e143_p5.md, rev_2/e143_report.md): stage 1 stopped "features insufficient" (no region narrower than lambda_4096 = 5.62e-4, min 2.8x;
6/6 cells undecided for stb1 and the contraction rival; observed max relative norm 1.23-1.45x vs threshold 10x; A2 homogeneity and endpoint
preservation fail for the real GGA+PW codec except at gamma = 4^+-5). The Codex result reading (rev_2/reading_E-0143-p1.md) sets the next step:
a GPU-free finite-horizon derivation. Do it:
1. Answer every review_2 point (adopted where / rebutted why); repair step 13 with the realizable pair of step 10.
2. Drop A2's positive-scale symmetry; write one PW-S8 period transition of the real codec (half/FP8 rounding, saturation, column/group scale
   recomputation, queue expiry), expand E_end = Phi E_start + sum Phi J, and keep the signed projection in
   r_end^2 = 1 + 2<S_end,E_end>/|S_end|^2 + |E_end|^2/|S_end|^2, including within-period prefixes.
3. Either give a sufficient condition fixing the projection sign on a pre-declared input / initial-state set, or exhibit an implementable pair
   in the same set with opposite signs. Compare the resulting bound to the scalar contraction bound below the 10x threshold, per cell.
4. Stop rule (state it as the verdict if hit): if no decision difference at finite horizon can be derived from one PW period's implementation
   branches and the input set, say so; then STB-1 is not an allocation rule and Eq. 8 stays the baseline.
Held-out heads (19,14), (19,15), (22,16), (22,17) stay untouched. Your final message is the whole revised derivation (same format); write no files.
