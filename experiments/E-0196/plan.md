# E-0196 (track kv): with one strong 2-bit code on both sides, does lowering KV only when memory is full beat static at 185 MB?
Setting as E-0195: Qwen3.5-4B, 4-bit AWQ weights, state rounded to FP16 at every token in all arms, temperature 1, top-p .95, top-k 20, presence penalty 1.5, 32,768 tokens, no restart. KV budget 185 MB = all stored blocks at the last token, computed (the exact live window adds 4.2 MB, equal in both arms); signs need no storage if made from the block number.
Why: E-0195 left it open on 128 questions (natural +4.5 [0.2, 9.2] post hoc, enforced end +2.7 [-1.4, 7.4]), and there the two sides had different 2-bit codes. Published, never ours: lowering when full (PM-KVQ 2505.18610, Downshift 2612.18060), the code (KVarN 2606.03458 + random signs). Both prior answers GO: no published comparison holds code and bytes fixed; PM-KVQ and MultiAlloc (2610.18642) point opposite ways.
Questions: 512 MATH train level 5, in none of the earlier sets (code/items.py; order fixed by Random(196)); prompt form rebuilt exactly on 130 of 130 recorded rows.
## Arms (same questions, same seeds, both arms mixed in every job)
 S  static: layers 7, 11, 15 at 3 bit, the other five at 2 bit, from token 128 on
 D  the same final widths, but new blocks come in at 4 bit and go down only while the stored blocks are over 185 MB: oldest first, all to 3 bit before any to 2; 4 > 3 merges stored levels, 2 bit is coded from the STORED values with the same code as S (nothing is kept from before, so it can be deployed)
D - S = the timing, with what it brings: rounding twice, and the 3-bit step.
## Stages
 Smoke: small budget, 900 tokens: ledger never over the budget; every step down happens; slope of the 2-bit values and their error as in S; a D row equals its 4-bit twin token for token until the first step down.
 Stage 1: 512 questions x 1 seed x 2 arms, then the enforced end at 32,640 (E-0195 step 4) on all unended texts.
 Stage 2: a second seed, UNLESS stage 1 natural D - S is +1 or less (stop for futility; it can only lower the chance of a win). Final reading on all texts together.
## Reading (bootstrap over questions, right answers)
 WIN: natural D - S has its lower bound above 0. ROBUST: so has the enforced end. NO USE: natural upper bound under +3. Else OPEN with its half width (expected 2.9 after stage 1, 2.3 after stage 2). 'Not ended' beside it. Fraction forms normalised = second reading, told if it changes the verdict.
Forecast: natural +3, enforced +2.
What each changes: WIN -> D is the KV-only rival for the joint method, the timing itself has value, next = where it comes from and a second task; NO USE -> static with the strong code is the KV side of the joint plan and the track leaves timing.
Limits: one model, maths, one budget; static is one plan (E-0195: the same code at 2 bit everywhere, 159 MB, did as well, 0.0 [-5.5, 5.1]), not a search over all.
Cost: stage 1 24 x .65 + forced 8 x .6 = 20 GPU-h; stage 2 the same. Budget 40.

## Amended 2026-12-26 before any run (partner p1, all three points taken; where it differs from the text above, this holds)
1. Questions: 66 of the first 512 had been used before (E-0194, E-0187). New draw, same Random(196) order: a question is kept only if its id appears in no json / jsonl of this project (code/used196.py, rerun today), its text in no list of either project, and the three sets the partner named overlap by zero (asserted).
2. Signs belong to the logical block (question, seed, layer, K or V, first position), so a block has the same pattern in every arm and replay. Before, they were drawn from the order of writing.
3. Third arm F, static: the bytes S spends on three layers at 3 bit go to the prefix instead: the first 50 blocks at 4 bit, the rest 2 bit, same code, 184.96 MB at the last token. It never rewrites. D - F = the value of having ALL blocks at 4 bit while there is room and paying by rewriting.
WIN now needs D - S and D - F both with the lower bound above 0. If D beats S only: 'an exact prefix is enough', no credit to lowering. NO USE: D - S or D - F has its upper bound under +3. Futility after stage 1: either natural difference +1 or less.
Also reported: right answers among all questions ended before D's first lowering (D is 4 bit until then) and at the end, so the part from the early exact period is seen.
Limit: D in the lowered layers is coded twice; the contrast includes that. Cost: 36 sets x .65 + enforced end about 8 = 31 GPU-h a seed; budget 64.

4. (partner p2, before stage 1) S = D's widths at the token cap, block by block, from the driver's own planner for each prompt length: D ends with 12 to 29 of the newest blocks still at 3 bit in the 2-bit layers, which the first S did not have. So D - S = timing only, the same plan and bytes at the last token. F spends all spare bytes for its prompt length too (4-bit blocks from the first on). First lowering at 21,120 total tokens (planner + the 128 tokens the engine holds back), used by rd96.py.
