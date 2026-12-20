# PI vs Codex vs Gemini (blind), termination literature -> E-0179 next steps, 12-20 19:3x
Caution: Codex searched the web (links); Gemini's 2612.* ids (28608, 25599, 23920, 19947, 08359, 07603, 04034...) are UNVERIFIED and may not exist:
use none of them as evidence until fetched.
All three: (1) fix the codec mismatch first (cost tables under quad, 16-plan exits measured under nearest) -> nearest 2-bit tables, rerun gate;
(2) add a loop / trap term (Codex: excess repeat-continuation mass before onset, with healthy/legit-copy controls; Gemini: exit-vs-trap
log-odds log p_close - log p(repeat-continuations + pivots "Wait/But/Alternatively"); PI: loop-copy sensitivity);
(3) score only real closing opportunities (Codex: Bernoulli KL of POST-SAMPLER close prob -- Welleck 2002.02492: below the top-p/k cut the
stop hazard is exactly 0; Gemini: sentence boundaries; PI: reads where FP p_close is in its top 1 %);
(4) delayed / trajectory effects (PI: weight late reads; Codex: short paired branches at checkpoints to rerank a DP shortlist; Gemini: 512-token adjoint).
Codex only: first test whether rounding changes </think> eligibility on identical prefixes (mechanism) before trusting a closing cost; split caps
into loop vs non-loop and test entry vs persistence by restoring head groups before / after onset. Gemini only: one-sided (signed) drift + dual DP.
Order taken (zero generation, <= 4.2 GPU-h left in E-0179): S1 nearest tables + per-read features (FP p_close, post-sampler support, boundary flag,
repeat/pivot readout grads) in one pass; S2 score variants on the 16 plans; because several variants are scored on the same 16 plans, the best one
must then be confirmed on fresh equal-byte plans (S3) before any DP claim.
