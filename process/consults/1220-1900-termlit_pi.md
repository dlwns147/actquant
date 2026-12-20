# PI's own list (before reading Codex / Gemini), 12-20 19:0x
Gaps (from survey_1212 + our data): (1) termination-aware precision allocation: none published (our E-0179 C2 is the first gated one);
(2) no prediction of eventual cap/loop from calibration signals validated on held-out allocations; (3) spurious-termination work shows
</think> fails when attention to it is weak -- nobody checked whether quantized state weakens the CLOSING read vs the loop attractor.
Hypotheses: H1 caps split in two mechanisms: loop attractor (copy/induction circuit locking) vs failure to raise p_close at natural
closing points; heads matter differently for each -> a two-term cost (C2 + loop-copy sensitivity) should beat C2 alone, testable on
the 16 plans by splitting their no-exit runs into loop / non-loop. H2 error accumulation over length (first-passage): cost should
weight late reads more (hazard grows with length); test: C2 restricted to reads > 4K vs < 4K, which orders the 16 plans better.
H3 C2's weak rank corr is partly codec mismatch (quad tables vs nearest runs): recompute with nearest 2-bit (rtn2 block) tables.
Ideas: I1 C2 + loop term; I2 length-weighted C2 (hazard); I3 per-head importance by closing points only (reads where the FP model's
p_close is in its top 1 %); I4 dynamic: promote heads when a loop detector fires (runtime, costs bytes headroom).
