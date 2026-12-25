# E-0195 (track kv): lowering KV only when memory is full, measured without a restart; and why a restarted text ends more often
Setting = qtopics E-0573 step 2 (handoff 1226-kv-to-actquant.md): Qwen3.5-4B, 4-bit AWQ weights, state FP16 without a codec, temperature 1, top-p .95, top-k 20, presence penalty 1.5, 32,768 output tokens; 128 math questions x 2 seeds; budget 185 MB (all KV blocks, computed); right answers first, then not ended.
What is on record: dynamic (PM-KVQ widths, lowered when full) - static (same widths from the first token) = +7.8 [2.3, 12.9] right, CONDITIONAL: the dynamic arm was continued from a cut at 20,992 tokens and 4 bit continued from that cut (Z) already beats the uninterrupted 4-bit text (REC) by +3.9 [1.2, 7.0] right, -5.5 [-9.4, -2.0] not ended.
Three rival explanations of Z - REC: LUCK (one REC draw serves both math cuts); HISTORY (Z reads the prefix over exact KV, REC over 4-bit KV); PATH (reading a prefix at once against token by token in the engine, restart of the sampler).

## Step 1 (frozen 2026-12-26 08:4x, before any run)
The 126 of 256 texts still running at 20,992 tokens (185 MB binds at 21,120). Every arm below decodes the text TOKEN BY TOKEN from the original prompt with the recorded tokens forced up to the cut (hist, t_b), then goes on freely to 32,768: no restart. The sampler draws one uniform a step also while forced, so with the recorded seed the run IS the recorded one.
 R1, R2  4 bit throughout, two new seeds              M1, M2  PM-KVQ widths (layers 7, 11, 15 end at 3 bit, rest 2), lowered when 185 MB is full, sound conversion: M1 recorded seed, M2 the seed of R1
 X1, X2  KV exact (8-bit container) until the cut, all stored blocks then coded to 4 bit, 4 bit after it; seeds of R1, R2
 Z2      restart as qtopics' Z (prefix read at once over exact KV), 4 bit, a new seed. Z, REC, S (static) are the recorded runs.
Texts ended before the cut count as recorded in all arms.
GATE (smoke): REC's seed, 4 bit, forced to the cut, gives REC's own next 300 tokens on at least 3 of 4 texts. Else the arms are still valid as uninterrupted draws, but M1 is not 'the recorded text' and is read as a new draw.
Read, bootstrap over the 128 questions:
 1. BENEFIT = mean(M1, M2) - S. Main number, right answers. Shown if the CI is off 0.
 2. LOSS = mean(M1 - REC, M2 - R1): dynamic against 4 bit without a budget.
 3. RESTART = mean(Z, Z2) - mean(REC, R1, R2), not ended, and Z2 - mean(R1, R2) alone (all draws new). LUCK if mean(R1, R2) - REC takes half or more of -5.5 and Z2 - mean(R1, R2) holds 0. Real if Z2 - mean(R1, R2) is off 0.
 4. CAUSE, only if RESTART is real: mean(X) - mean(R). HISTORY if it is at least half of RESTART and off 0; PATH if X is as R and Z2 is not. A CI that allows both is said as open.
 5. On the same forced text (all 20,992 tokens): the sampler's chance of </think> and entropy, X - R by 2,048 tokens: does 4-bit history shift reading, and does it grow?
Forecast: mostly LUCK: RESTART -2, X - R -1 (not ended); BENEFIT +8 to +11 right; LOSS within 2.
What each changes: LUCK -> the +11.7 unadjusted number of qtopics was nearer the truth, branch designs are safe, on to 6.2 (time at 2 bit). HISTORY -> 4-bit KV itself costs right answers by lasting exposure, and 6.2 must have exact KV as its reference. PATH -> an engine matter: tell the lead, no branch against full comparison anywhere.
Limits: one model, math only, one budget; 126 texts give half widths of about 3 to 5 points on the 256 scale. Science and code follow only if step 1 shows a real restart effect or a benefit.
Cost: 18 jobs x 0.7 GPU-h + Z2 1.5 + smoke 0.3 = 14.4. Budget 18.
Amendment (08:3x, prior k1 GO / GO, before any run): 2612.29580 (4.5, Table 3) already shows rebuilds by prefill making texts end more often, by erasing accumulated rounding error of the STATE (bf16). So PATH holds a named, published rival: our state is rounded to FP16 every token. If Z2 beats both R and X, that is its account first, and the next arm is R with the state kept in FP32; nothing about restarts is claimed as ours. What stays open per both answers: the size of BENEFIT without a restart on a hybrid.
User: Slurm mainly, as many GPUs as useful; all sets go out at once after the gate.
## Step 2 (frozen 12-26 08:5x, before any run of it): PM-KVQ whole, without a restart
User: were the published dynamic KV baselines measured? No, only parts. 256 math texts, recorded seeds, 185 and 159 MB (stored blocks at 260 blocks).
 P185, P159  PM-KVQ as published (drv3.py pmkvq): each layer owns the memory of its final width at the horizon and is halved whole, in place, 16 > 8 > 4 > 2, when that is full, never under its final width; min / max codes, ends kept, own byte count (4,608 a token at 2 bit); final widths from {4, 2} by its integer program on its sensitivity (qtopics r30, windows from token 0, mixed texts): 185 MB = layer 31 at 4 bit, rest 2 (173.9 MB used; layer 7 nearly tied, math texts alone say 15); 159 MB = all 2 bit.
 Deviations: the 16-bit stage sits in an 8-bit container; no learned scaling of K (the engine's Hadamard rotation is there for every arm); calibration on 32 recorded texts, not 512 RedPajama ones.
 U185, U159  oldest block first, 4 > 3 > 2, sound conversion, recorded text forced to the cut: uninterrupted.
Read (question bootstrap, right first, then not ended): U - P at each budget = does lowering by age beat the published method; P185 - S and M - P185; P and U against recorded 4 bit. A gain of U over P is NOT ours as a method: age order and the 3-bit step are known; it says which rival is the strongest. 'Not shown' with its half width when the CI holds 0.
Forecast: at 185 MB P falls all but one layer to 2 bit at 17.5K tokens, U only from 27.6K: U - P +3 right; at 159 MB +2.
Owed after it: Downshift (nested codes, its layer order). BreadthKV and ThinKV drop tokens (outside D191): separate table, reference only.
Cost: 12 full sets x 0.6 + 7 forced sets x 0.7 = 12 GPU-h; budget 18 -> 34.
Gate read (12-26, before any arm of step 1 or U): FAILED, 0 of 4 texts keep 300 tokens (0, 16, 41, 84). Cause measured (code/gate.py, gate.txt): on the same forced tokens the copy's entropy differs from the recorded run's by .008 a token, from the first step on, mean about 0, NOT growing over 21K tokens: arithmetic of another batch size / card, as E-0184 saw; the random draws are in step. By the rule above M1, U185, U159 are new uninterrupted draws from the recorded prefix, unbiased, no longer paired token by token with REC. Exactly paired: arms of one job (M2 with R1; X with R). LOSS is therefore also shown as M2 - R1 alone. First hint on HISTORY: X (KV exact) differs from REC by .009, hardly more than the copy with 4-bit KV (.008).
