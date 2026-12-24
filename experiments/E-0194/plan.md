# E-0194 plan (frozen 2026-12-24 04:10, before any run; consult process/consults/1224-0405-why/agreed.md)
User 12-24: solve WHY the best state plan is best before the dynamic goal; analyse with Codex; no loose plan comparisons. Widths are not changed: the exact model gets one measured part of a plan's error at a time.
On record (E-0192, 200 non-benchmark prompts x 2 seeds, cap 16,384; closed / right of 160 maths): exact 43.8 / 20.0; exact + old-content loss of DB7 (LDa) 44.0 / 20.9, of HX1017 (LHa) 49.8 / 25.6, of the cured HX1017 (LUa) 58.2 / 33.1. E-0193 step 5: on MATH the plan's 13.6 points over the FP16 state vanish when both are forced to close.
Found on CPU: 399 heads forget in both DB7 and HX1017 (losses correlate 0.99, sum -17.9 / -17.7); 84 heads forget only in DB7 (sum -3.6; 41 of them in layers 10-14); 22 only in HX1017. Forgetting heads already change by 0.195 of their size per write in the exact model, the others by 0.039.
Prior work: faster decay shortens reasoning, raises accuracy (2611.40077); cannot forget, cannot stop (2612.29580). So 'forgetting helps finishing' is not ours; WHICH heads, and why the plan gets it right, is open.
Step 1 (solving or finishing): exact and LUa maths texts still thinking at 14,336 cached tokens get </think>, then go on to 16,384; ended texts keep their score. FINISHING if forced LUa - exact < +3; ALSO SOLVING if >= +6.5 with CI above 0; else open.
Step 2 (two-sided): LDs = DB7's loss on the 399 shared heads only; LDo = on its own 84 only. Free, 200 x 2. TWO-SIDED if LDs - exact > 0 with CI above 0, LDo - exact < 0 with CI below 0 (closed). NO HARMFUL HEADS if the lower CI of LDo - exact > -3. Else open.
Step 3 (does it matter which): LUa's constants permuted inside each layer among 8 heads of like native change per write (one permutation per seed set, LP0, LP1; 333 of 416 forgetting heads stay, sizes move). SELECTIVE if LUa - LP >= +7 closed with CI above 0; GENERIC if the CI lies within +-5; else open. Weak on purpose at the head level: it moves mostly sizes, so SELECTIVE would be strong and GENERIC only says sizes among like heads do not matter.
Forecasts: step 1 finishing (+1); LDs +6, LDo -4; LP 53.
What follows: two-sided -> find what the 84 hold that later tokens need (signed effect of old content on the next token, no accuracy), and predict a held-out plan. Not two-sided -> the difference is size in a few heads (8,28; 0,31; 9,18): test those.
Budget: 6 free runs x 0.8 + 2 forced x 0.5 = 5.8 GPU-h.

## Amended 2026-12-24 04:12 after partner p1, before any run (all three points taken)
- Step 1 FAULT fixed: my spec moved t_b to the end of the forced text and the switch to the exact state fires at t_b, so 14K tokens would have been replayed with the quantized state. Now the switch is in sched at 1, as in the saved runs. Must hold: the log-probabilities of the forced tokens equal those of the saved run up to the close (median difference < 0.05 nat); else not read.
- Step 1 rule, forced LUa - exact (right): FINISHING if the CI holds 0 and lies inside +-6.5; ALSO SOLVING if >= +6.5 with CI above 0; SOLVING COST if the CI is below 0 (better finishing hides worse solving); else open.
- Step 2: LDs replaced by LDp = DB7's loss with its own 84 heads protected, everything else kept (LDo + LDp = LDa; my LDs had left out 285 small coefficients). Rescue = LDp - LDa, harm alone = LDo - exact (closed). INDEPENDENT HARM: rescue CI above 0 and LDo - exact CI below 0. HARM ONLY IN THE BACKGROUND: rescue only. NOT THESE HEADS: rescue's upper CI < +3. Else open. Expected rescue if they explain the plan gap: about +5.8 (LHa - LDa).
- If NOT THESE HEADS: not 'a few strong heads' (withdrawn as the default), but back to what the mean law leaves out: DB7's real codec loses 8.5 [4.8, 12.5] beyond it. Then the matched-text comparison of the residual of DB7 and HX1017 in what later queries read and in the exit logits (E-0192 partner p6), taken up again since the user put this question first.

## Step 1b: was the answer already in hand? (frozen 2026-12-24 04:35, before any output; partner E-0193 p4, taken)
A forced close still leaves room to reason inside the answer (rescued FP16 texts go on for a median 905 tokens), so step 5 of E-0193 shows that CLOSING repairs the score, not that the answer was in hand. A text search (held194.txt) finds the right proposal in only 10 of 62 rescued FP16 texts, but misses other spellings: a lower bound, no verdict.
Test: the same texts (FP16 75, 7 MB 37), after </think> the answer box is opened at once, 64 tokens. IN HAND if >= 2/3 of the rescued texts (62, 26) give the right box; STILL TO DERIVE if <= 1/3; else MIXED. Reported per arm. Forecast: 65 %.
What follows: in hand -> forgetting ends needless checking; still to derive -> closing changes the way of working and restores progress, and the state's part is keeping the text on a line that does not advance.

## Step 1c: step 1 without the cut (frozen 2026-12-24 04:59, after reading step 1, before any output of 1c)
Why: in step 1 the forced texts had only about 2,100 tokens left before the 16,384 cap: 150 of 234 exact and 124 of 180 LUa answers were cut while still working, so 'forced right' still mixes finishing with solving.
Test: the same forced texts (g_EX, g_LUa) with the answer box opened at once after </think>, 64 tokens (code/mk194c.py). Texts that closed by themselves keep their score. Same rule on LUa - exact (right): FINISHING if the CI holds 0 and lies inside +-6.5; ALSO SOLVING if >= +6.5 with CI above 0; SOLVING COST if the CI is below 0; else open. Also reported: share of the opened boxes that are right, per arm. A box answer measures what is in hand at 14,336 tokens, not what more time would give. Forecast: +4, open or finishing.

## Step 4: the write residual of the 84 heads, and HX1017's own 22 (frozen 2026-12-24 05:02, before any output; process/consults/1224-0505-why2/agreed.md)
Widths of a class of heads are changed only as a switch for their error (not an allocation test, bytes unequal).
4a, real codec, base DU (DB7 with the weak update cured, closed 33.2): N84 = only DB7's own forgetting heads near exact (8 bit); N407 = only the other two-bit heads near exact. Known: all 491 near exact +12.5. THE 84 CARRY IT if N84 - DU >= +6.2 closed (half) with CI above 0; NOT THE 84 if its upper CI < 5; PER HEAD if only N407 - DU >= +6.2 with CI above 0; else open / both. 200 prompts x 2 seeds each.
4b, exact model with only the loss of old content, 2 x 2: 22 HX-only heads from HX1017 or DB7, every other head from HX1017 or DB7. Known corners LHa, LDa (5.8 apart); new LDf (DB7 + HX's 22), LHf (HX1017 with DB7's values in the 22). THE 22 if their main effect >= +2.9 closed with CI above 0 and the rest's CI holds 0; THE REST the other way round; else open.
Forecasts: N84 +6, N407 +7; 22 heads +4.
What follows: the 84 carry it -> test Codex's residual-only subtraction in deployed DB7, then the head property (residual x persistence x read) on a held-out plan. Not the 84 -> HX1017's advantage over DB7 is not protection of slow heads; look at the 407 shared heads through layers 10-17.
Budget: 8 runs x 0.8 = 6.4 GPU-h.

## Step 1d: when is the answer in hand, plan by plan? (frozen 2026-12-24 05:10, after reading 1b, before any output of 1d)
Why: 1b says that at 14,336 tokens the answer is in hand in 95 / 92 % of the texts that never closed. If that also holds for DB7, the plan ranking on MATH is a ranking of STOPPING, not of solving. But 1b cannot tell when the answer came, nor whether the model knew it without thinking.
Test: recorded MATH texts (88 items x 3 seeds) of HX1017+RSR, DB7+RSR and the FP16 state, KV 3 bit; at T = 0 (empty thinking), 2,048, 4,096, 8,192 and 14,336 cached tokens the thinking is closed and the box opened at once (64 tokens). A text that ended before T keeps its score. H(T) = share right.
Rules: (i) HX1017 - DB7 at 14,336: STOPPING if the CI of the box gap holds 0 and the gap is at most a third of the natural gap; SOLVING TOO if the box gap is at least two thirds of it with CI above 0; else mixed. (ii) mean of H over 2,048-8,192: FASTER PROGRESS for the plan ahead if the gap is >= +5 with CI above 0; SAME PROGRESS if the CI lies inside +-5; else open. Same two for HX1017 - FP16. (iii) T = 0: if H(0) >= 80 % the items say nothing about solving (known without thinking).
Forecasts: (i) stopping; (ii) same progress; (iii) H(0) about 45.
What follows: stopping + same progress -> the root question becomes how the state error changes the probability of closing once the answer is in hand (E-0191 h), and the head property is its effect there. Faster progress -> forgetting changes the search itself.
Budget: 6 runs x 0.4 = 2.4 GPU-h.

## Amended 2026-12-24 05:16 after partner p3, before any output of 1d or 4 (both points taken)
- 1d: a text that closed before T but is still writing its answer (no box yet) also gets the box opened at T (specs h_ARM_x), so no answer from after T is credited to H(T). Rules unchanged.
- 4a: all four corners are used: N84 - DU (the 84 alone) and N8 - N407 (the 84 when the 407 are near exact), and their difference. The 84 are set aside only if BOTH upper CIs are < 5. Only the second >= +6.2 with CI above 0: the two groups hold recovery back together. The first: residual-only test in deployed DB7.

## Step 5: is the gain of forgetting in three heads? (frozen 2026-12-24 05:29, before output; steps 3 and 4b not read)
Seen: step 2 says 399 + 84 heads losing old content as in DB7 (sum -21.7) change nothing against exact (LDo +0.8, LDp +0.2, LDa +0.2 closed). LUa (sum -21.2) gives +14.5, LHa (-19.1) +6.0. LUa and LHa differ by more than 0.1 in three heads only: (8,28) -0.064 -> -0.250, (0,31) -0.118 -> -0.286, (9,18) -0.029 -> -0.188. So 'any forgetting shortens' is as unlikely as 'slow heads must remember'.
Arm L3: exact model, only these three heads lose old content, at LUa's values; every other head exact. 200 prompts x 2 seeds.
A FEW HEADS if L3 - exact >= +7.2 closed (half of LUa's) with CI above 0; NOT THESE THREE if its upper CI < 5; else open. The three were picked after LUa - LHa was seen, by size of loss only.
Forecast: +7. What follows: a few heads -> what do they hold, and how does losing it raise the closing probability once the answer is in hand (replay on 1b texts, token by token).
Budget 1.6 GPU-h.

## Step 6: HX1017's own 22 heads (frozen 2026-12-24 06:20, after seed 0 of step 4b seen through partner p4: +14 closed in both backgrounds, the rest -8.5; seed 1 of 4b and L3 not read by me)
6a. L22: exact model, ONLY the 22 HX-only heads lose old content, at HX1017's own values (about 0.05 per write each, sum -1.0 of -19.1). 200 prompts x 2 seeds. SUFFICIENT if L22 - exact >= +7.2 closed with CI above 0; NOT if its upper CI < 5; else open. Forecast +13.
6b. Token by token on the SAME text (exact's own seed-0 maths texts, forced; exact against L22 law from the first token): at every token log p(</think>); for texts still thinking at 2,048 / 4,096 / 8,192 cached tokens the thinking is then closed, the box opened and the gold answer forced: its log-probability. Close hazard = sum of p(</think>) over the thinking of a text.
 LOCAL STOPPING if the summed hazard after token 2,048, L22 over exact, is >= 1.3 with CI above 1 (free runs, exact 43.8 to 58 closed, would need about 1.5); THROUGH THE TEXT if its upper CI < 1.15; else open. RETRIEVAL if the gold answer gains >= 0.2 nat at 2,048-8,192 with CI above 0. Prompt bootstrap. Replay check: exact's replayed token log-probabilities equal its saved ones (median < 0.05).
What follows: LOCAL -> which of the 22, and what they hold when the answer is in hand; THROUGH THE TEXT -> what the text does differently (checks again / moves on) after small changes. Then a rule for these heads without accuracy, and a held-out plan.
Budget 1.6 + 1.2 = 2.8 GPU-h.

## Step 6c: which of the 22 raise the closing probability? (frozen 2026-12-24 06:42, after the long replay of 6b was read)
6b read (long part): on the same text the summed close hazard after token 2,048 is 1.99 [1.74, 2.28] times exact's, 96 % of texts up; gold answer -0.014 [-0.049, 0.022] nat; exact's own tokens -0.008 nat. LOCAL STOPPING, no RETRIEVAL.
Test: the 32 texts with the largest exact hazard, forced, each under 24 head sets in one batch (none, all 22, each alone; code/lin194r.py). Effect = log ratio of summed hazard over the texts, text bootstrap. A head CARRIES if alone it gives >= 1/4 of the 22's log ratio with CI above 0. SPARSE if the carrying heads (at most 5) sum to >= 2/3 of it; SPREAD if no head reaches 1/4; else open. Control: row 'all' repeats 6b's ratio on these texts within 10 %, row 'none' repeats exact's saved log-probabilities (median < 0.05).
Forecast: sparse, layers 16-23. Budget 4 x 0.5 = 2 GPU-h (L40S).

## Step 6d: WHAT old content in the 22 heads keeps the thinking open? (frozen 2026-12-24 06:47, before output of 6c or 6d; process/consults/1224-0650-gate/agreed.md)
Test: the 32 texts of 6c, forced; the 22 heads lose old content at the same rate, but only the content written by one source (shadow state, code/lin194s.py; the loss is linear in the source): prompt; doubt / checking sentences (12 % of the thinking tokens); conclusion sentences (5 %); ordinary sentences matched to the doubt ones in tokens and place; the first 1,024 thinking tokens; everything but prompt and doubt; everything (full); nothing. Labels by word lists, made before any output (code/mk194k.py).
Share(X) = log hazard ratio of X / that of full (summed close hazard over the thinking; text bootstrap).
 PROMPT if share(prompt) >= 1/2 with CI above 0. STALE DOUBT if share(doubt) >= 1/2 and doubt - matched > 0 with CI above 0. NOT THE CONTENT (sharpening, Codex's rival) if share(rest) >= 1/2 and doubt - matched holds 0. Else SPREAD, reported as measured.
Checks: full = arm 'all' of 6c within 5 % in log hazard ratio; none = exact's saved values.
Forecast: prompt 0.3, doubt 0.3, matched 0.1. Budget 2 x 0.5 = 1 GPU-h.

## Step 7: the published rule against the 22 (frozen 2026-12-24 06:49, before output of 6c, 6d, 7)
2612.29580 shortens the memory of the slowest 10 % of heads (77) without rounding: fewer budget hits, better accuracy, p(</think>) up at the same text. So those three facts are not ours. Arm S77: exact model, the 77 heads with the longest native memory in our own measurement (HX1017_ou moments, as who194.py) lose 0.05 of old content per write (the 22's typical value; their factor is not given). 200 prompts x 2 seeds free, and the long replay of 6b.
 PUBLISHED RULE ENOUGH if S77 - exact >= L22 - exact (14.0) minus 4 by point estimate and the CI of L22 - S77 (closed) holds 0. WHICH SLOW HEADS MATTERS if L22 - S77 >= +5 with CI above 0. Else open. Also read: right, wrong finished.
Forecast: S77 +5. Budget 1.6 + 0.5 = 2.1 GPU-h.

## Step 8: ONE head? (frozen 2026-12-24 07:06, before any output of step 8; S77 not read)
6c: head (17,28) alone gives 52 % of the 22's log hazard ratio on forced text. Seen afterwards: it forgets in every plan or arm that closes more (HX1017, HG7, LUa, LHa, L22, LDf) and in none that does not (DB7, W5S, LDa, LDo, LDp, LHf, L3, LP0, LP1). That is hindsight; this step tests it.
Free arms, exact model, 200 prompts x 2 seeds: T1 = only (17,28) loses old content (-0.043); T21 = the other 21 of the 22.
 ONE HEAD CARRIES if T1 - exact closed >= +5 with CI above 0. NOT IT ALONE if T21 - exact also has CI above 0 (then both parts are reported). Forecast: T1 +8, T21 +6 of the 22's +14.0; right T1 +5.
Real codec, unseen plans, the cause as a forecast (8b): DB7 with (17,28) at HX1017's width (2 bit, fewer bytes) against DB7; HX1017 with (17,28) at DB7's width against HX1017. The write law of a width in this head is known (2 bit: loses 4.3 % of old content per write; DB7's width: none, but its writes are weakened 60 %). Forecast: closed +6 and -7. PREDICTED if both have the forecast sign with CI beyond 0.
Budget 2 x 1.4 + 2 x 1.6 = 6 GPU-h.

## Step 9: WHY these heads: the signed effect of every head's forgetting (frozen 2026-12-24 07:08, before any gradient)
Measure (code/grad194.py): exact model, forced text, one backward pass through all tokens and layers: dH/da, dH/db, dH/dc for all 768 heads (H = log summed p(</think>) over the thinking; a, b, c = mean write law of a width: loss of old content, weakened writes, loss of the leaving write) and the same for N = the text's own log-likelihood. Texts: the 32 of 6c (check), then 64 fresh non-benchmark texts not used in 6c (rule).
9a check: over the 22 heads, gradient x a against the measured single effects of 6c. USABLE if Spearman >= 0.8, (17,28) is first, and the sum is within a factor 1.5 of 0.773; else the gradient is averaged over the path 0 -> plan (3 points) and judged once more; else dropped.
9b consistency (known arms, not a test): sum over heads of a x gradient orders L22, LUa, LHa, LDf above LDa, LDo, LDp, LHf, L3, LP0, LP1, S77.
9c question it answers: is (17,28) exceptional among all 768 (rank), or is it one of many that happened to be cut? What share of all heads has a positive effect?
9d the rule and its forecast on unseen plans are written after 9a-9c and before any run of such a plan.
Forecast: 9a holds at a = 0 with some overshoot in slow heads; (17,28) in the first 5 of 768. Budget: check 0.8, fresh 1.5 GPU-h.

## Step 10: does the old part of the readout act by WHAT it says or by being there? (frozen 2026-12-24 07:12, before any output; Codex 1224-0710)
Head by head on the 32 texts of 6c (code/patch194.py): exact states; the readout r_X = r_Y + O (r_Y = readout after the loss of old content, O = what is lost) is replaced before the per-head RMSNorm. Arms: none (r_X), full (r_Y), rot0 / rot1 (r_Y + O turned by a fixed random rotation of the value space: same size, no meaning), other (r_Y + another text's O at the same place, scaled to |O|). Heads: (17,28); (18,18) (opposite sign); (10,12); all 22.
Kept share K(arm) = 1 - log ratio(arm) / log ratio(full): how much of the closing brake survives when O is replaced.
 DILUTION (its presence alone holds back) if K(rot, mean of two) >= 2/3 and CI above 1/3. ACTIVE CONTENT if K(rot) <= 1/3. Then K(other) >= 2/3 = a STANDING signal, the same in every text ('still working'); K(other) <= 1/3 = specific to the text. Else as measured.
Check: full = 6c's single effect within 10 % for (17,28) (+0.367) although KV is fp here.
Forecast: rot K 0.3, other K 0.7 for (17,28): a standing direction, not text content (6d: no source of content carries it). Budget 4 x 0.25 = 1 GPU-h (L40S).

Amendment to steps 9 and 10 (12-24 07:27, after partner p5; 8 of 32 texts of (17,28) seen, no gradient seen): the reference is 6c without the text's own </think> position (step6c_nolast.txt), because grad194 / patch194 leave it out. 9d must beat a native-memory rule with the same write-law coefficients; a tie goes to native memory.

## Step 11: WHAT of its own past does (17,28) read when it holds the closing back? (written 12-24 07:38, after step 10 on this head; exploratory, by reading tokens)
The readout at token t is exactly a sum over earlier tokens i: be_i (u_ti . k_i) v_i, with u the query carried back through decay and overwriting. Multiply by dH/d readout (code/dump194.py, all later paths): every earlier token gets a signed share of the closing probability, split by age. Read: (a) the share by age and by position; (b) the words that hold back most and those that push, at the 20 most likely closing places of each text; (c) does the head read places SIMILAR to the present one (query-key overlap against text repetition)? A statement from this step is tested on fresh texts before it is told as a cause.

Amendment to step 9 (12-24 07:39, after the gradient of 8 of the 32 texts): d/da at a = 0 has the right order and signs ((17,28) first, Spearman 0.74) but is 20-30 times too large: an infinitesimal loss acts on content of thousands of writes, a real one saturates. The once-allowed second form is therefore not three points along a but the finite change itself (code/tap194.py): effect of head h under a law = sum_t dH/dy_t . (y_law,t - y_exact,t), y after the head's RMSNorm. Same USABLE rule as 9a (Spearman >= 0.8, (17,28) first, sum within a factor 1.5 of the reference 0.943). If it fails, dropped. Laws: every head forgetting (F), and the measured laws of HX1017, DB7, W5S.

## Step 11b: does (17,28) hold the closing back by reading the OPENING of the thinking? (frozen 12-24 07:50, after reading 4 of the 32 texts of step 11, which show the opening ('<think> Here's my thought process ... 1. **Analyze the Request:**') as the strongest brake at finished answers)
Test (patch194.py SRC=1; the readout is linear in its sources): remove from the readout only the lost part that came from: open = last 4 prompt tokens and first 28 of the thinking; early = next to 1,024; late = the rest; allbut = everything but open. Same 32 texts, (17,28) and all 22.
 OPENING if share(open) >= 1/2 with CI above 0 and allbut <= 2/3. NOT THE OPENING if share(open) <= 1/4. Else as measured. If OPENING: repeated once on 32 fresh texts before it is told as a cause.
Against it stands 6d (first 1,024 tokens: only 0.12 of the 22's effect, prompt 0). Also noted: 'other' of step 10 takes the other text's readout at a moment that is not a closing moment, so its result says 'what THIS query reads', not 'content special to this text'. Forecast: share(open) 0.4 for (17,28).

## Step 12: is the closing made by the STATE at the moment or by the TEXT written before? (frozen 12-24 07:58, before output)
Facts that force it: T1 (17,28) alone gives nothing in free generation though 52 % of the forced hazard; on the 128 of 160 forced texts outside 6c's selected 32 the forgetting changes the chance of closing by +0.1 (L22) and +1.2 (S77) points up to 8,192, while free generation gains +8.4 and +20.6 by then (forced, all 160: +5.1 [3.3, 7.0], +7.9 [5.2, 10.9]). So 6b's LOCAL STOPPING explains a part only. Unfinished texts are not loops (0.3 %).
Test, 2 x 2 on 64 random maths prompts: texts written freely by exact or by L22 (thinking, up to the cap), each read by the exact state and by the L22 state (patch194.py SRC=2). H = summed p(</think>), the text's own close left out, over tokens up to 16,384; S = chance to close somewhere.
 TEXT share = [H(L22's text, exact state) - H(exact's text, exact state)] / [H(L22's text, L22 state) - H(exact's text, exact state)], prompt bootstrap (log scale also shown). PATH if >= 1/2 with CI above 0, STATE if <= 1/4, else BOTH. Checks: each writer read by itself = its saved values (median < 0.02).
Forecast: BOTH, text share 0.4. Budget 2 GPU-h. If PATH: compare what is written (same prompt, first divergence, number of returns to a finished answer).
Amendment to step 12 (12-24 07:58, before any output): the drawn 64 prompts show almost no free gain (22 against 25 closed), too weak a sample. Now all 160 maths prompts, seed 0, up to 8,192 tokens, for two arms: L22 and S77 (free gain by then +8.4, +20.6). Cells exact text x {exact, L22, S77} are the replays p_long_*; new cells: L22's and S77's text x {exact, own state}. Same rule, per arm; S77 decides PATH / STATE where L22 is too noisy.

## Step 13: same prefix, right after a stated answer: close or REOPEN? (frozen 12-24 08:01, before output; process/consults/1224-0805-path/agreed.md)
44 maths prompts (non-benchmark), exact's text cut after its first paragraph that states an answer (1,024 to 6,144 tokens; code/mk194q.py), forced from token 0 under each arm's law, then 1,024 free tokens, 4 seeds. Arms: exact, T1, L22, S77.
Read: C = closed within 1,024; S1 = chance to close in the first 128 free tokens (summed over the saved probabilities, common text still near); R = the first paragraph that reopens (check again, alternative, redraft, doubt; word list, 40 blind samples read) comes before any close; prompt bootstrap.
 SAME-PREFIX EFFECT if C(L22) - C(exact) or C(S77) - C(exact) has CI above 0 (forecast +10, +20, T1 +2). If neither: the gain is not made after a stated answer at all; look at how the answer is reached instead.
 REOPENING if the closing gain is matched by a fall of R and the closing chance in the first 128 tokens explains less than half of it; DIRECT STOP if more than half.
Budget 4 x 0.35 = 1.4 GPU-h.

## Step 14: is (10,12) the common cause of L22 and S77? (frozen 12-24 08:02, before output)
T21 (+11.8) and T1 (+0.5) remove (17,28). (10,12), native memory about 2,300 writes, is the only head shared by the 22 and the 77 slowest; it forgets in every arm / plan with a gain (LUa, LHa, L22, LDf, T21, S77, HX1017, HG7) and in none without (LDa, LDo, LDp, LHf, L3, LP0, LP1, T1, DB7, W5S). Hindsight again: tested as (17,28) was.
Free arms: U1 = only (10,12); U21 = the 22 without it; U76 = the 77 without it. 200 prompts x 2 seeds.
 COMMON CAUSE if U1 - exact >= +7 with CI above 0. NECESSARY if L22 - U21 >= half of L22's gain (7.0) with CI above 0. NOT IT if U1 - exact has CI below +5. If NOT IT, no further single head is tried from such a pattern: the gain is a sum over many heads and the rule must be a sum.
Forecast: U1 +5 (half believed: on forced text it had the largest effect, +1.6 points, in the third of texts least likely to close, but others had 1.5). Budget 3 x 1.4 = 4.2 GPU-h; U1 first.

Step 9e: the second form on RANDOM texts (frozen 2026-12-24 08:14, after 16 of the 32 selected texts of 9 were read, before any output here)
Why: the 32 texts of 6c were chosen for high closing chance; on the other 128 the forced gain is far smaller. 48 of the 160 maths texts at random (seed 194, specs/r48.json, thinking up to 8,192 tokens). Laws F, HX1017, DB7, W5S, HG7.
Forecast of the chance to close somewhere: S = 1 - exp(-h exp(E)), h = - sum log(1 - p) of the exact replay, E = predicted change of log H (sum over the heads of an arm).
Checks: (i) measured forced change of S on the same 48 texts for L22 and S77 (p_long replays): USABLE HERE if S77 > L22 is predicted and both predicted changes are within a factor 2 of the measured; (ii) known real-codec order of the plans, HX1017 47.2, HG7 45.8 above DB7 33.8, W5S 30.8 closed (HG7 not looked at under this form before): both of the first pair above both of the second.
If (ii) holds and (i) fails: ordering only. If (ii) fails: the mean write laws do not carry the plan difference and no plan is forecast from them.
Then 9d on the same 48 + 32 texts: compared with native memory given the same write laws.
Forecast: (i) L22 pass, S77 over by 2; (ii) holds. Budget 6 x 0.6 = 3.6 GPU-h.

## Step 13b: is the closing after a stated answer made by what was forgotten BEFORE it or by forgetting AFTER it? (frozen 2026-12-24 08:24, before output; agreed blind with Codex, process/consults/1224-0825-fork)
Same 44 prompts x 4 samples, same prefix, same seeds as step 13. The law of L22 (and of S77) acts only on writes before the cut ("pre": the state arrives without the old content, then exact) or only after it ("post": the state arrives exact, then forgets). No heads or sizes change. With the two runs of step 13 this is a 2 x 2.
Share kept = [C(arm) - C(exact)] / [C(law all along) - C(exact)], C = closed within 1,024 tokens, prompt bootstrap.
 CARRIED STATE (an accumulated brake is gone) if share(pre) >= 1/2 with CI above 0 and share(post) <= 1/2 or its CI touches 0. ONGOING (forgetting during the check) if the reverse. BOTH if both CIs are above 0 and both shares >= 1/4. Else as measured. L22 decides, S77 is the replication.
Checks: on the prefix, "post" has exact's log p(close) and "pre" has the law's (median abs difference < 0.02).
Forecast: L22 post 0.6, pre 0.5 (slow heads lose the old content within 20 writes at 5 %, so both work); an early gain (128 tokens) only for pre. Budget 4 x 0.35 = 1.4 GPU-h.
Amendment to step 13b (12-24 08:28, before any output; partner p6): the first switch replaced a tensor the CUDA graph had already captured, so it could have stayed at its first value, and my prefix check would have passed in exactly that case. Jobs cancelled before they started. Now one tensor written in place, and a counter inside the graph: the writes that really got the law must equal the wanted number in every row and layer (else the run fails, no reading). code/lin194sw2.py.

## Step 12, second form (frozen 2026-12-24 08:35, before output; replaces step 12; partner p6)
Texts: written by exact (p_long), L22, S77 (x_L22, x_S77), 160 maths prompts, thinking up to 8,192 tokens, the text's own close INCLUDED. Readers: exact and the forgetting state. h = sum over tokens of the sampler's own p(close) (top-20, top-p 0.95).
Calibration first: for a writer read by itself, mean h must equal the observed share closed (exact 15.6, L22 23.8, S77 33.8) within its bootstrap CI (a sum of true hazards up to the first close has the closing chance as its mean); else no attribution.
Then per arm A: STATE part = mean of [h(text X, A) - h(text X, exact)] over X = exact's and A's texts; TEXT part = mean of [h(A's text, R) - h(exact's text, R)] over R = exact and A; they add up to the gain. Shares with prompt bootstrap. TEXT if its share >= 1/2 with CI above 0, STATE if the text share <= 1/4, else BOTH. S77 decides (larger gain).
After step 13 (same prefix: +16.5, +23.9 within 1,024 tokens after the answer) forecast: STATE part 0.7. Budget 8 x 0.35 = 2.8 GPU-h.

## Step 9d: two UNSEEN plans in the real codec, our cause against 'the slowest heads forget' (frozen 2026-12-24 09:06; process/consults/1224-0900-heldout/agreed.md; no run of either exists)
Condition: 9e (ii) holds on all 48 random texts. Then code/mk194r.py is run once on all texts and its two plans are taken as they come.
Both: bytes of HX1017 exactly (same number of heads at 2 / 3 / 4 / 6 / 8 bit), only widths whose write law is measured (HX1017, DB7, W5S), standing rounding noise within 5 % of HX1017 (in all, and by quarter of the depth), not above it in the 84 heads.
A = largest summed effect on the closing chance (E, stratified over the 160 maths texts: the 32 of largest hazard all computed, the other 128 through the random draw). B = the longest-lived heads lose old content most (rank of native memory x loss per write; the idea of 2612.29580 put into a bit plan; not their code). Each keeps >= 95 % of its own attainable gain; within that they disagree most.
Seen before freezing: a dry run on 59 of the texts gives A +6.8, B -0.9, HX1017 +3.6, DB7 -0.1 points of E, slow score B 6.9, A 5.8. DB7 has the highest slow score of the known plans (7.5) and closes little (33.8): the slow rule already misorders them, but DB7 also carries more noise.
Run: real codec, the 200 prompts x 2 seeds of all arms, cap 16,384 (2 x 1.4 GPU-h).
 PREDICTED if closed(A) - closed(B) has its CI above 0 and is >= +5. REFUTED if its CI is below +5. The slow rule is right if CI below 0. Also: A against HX1017 (forecast +3, not decisive).
 Use: right answers per attempt, A - B CI above 0, and A - HX1017 not below -3; else 'closes more, not better'.
Forecast: A - B closed +10, right +6. Weak points known: E still credits (17,28), which alone gave nothing, with about a quarter of A - B; and it overpredicts permuted arms.
Step 9d, plans fixed (12-24 09:16, before any run): 9e (ii) holds (below), condition met. The first build let the noise of the 84 heads rise far above HX1017 in both plans (31-39 of them at 2 bit) against the frozen line 'not above it'; the bound was a slip in the code. Rebuilt with at most +5 % there: A E +6.5, B +1.3 points (HX1017 +3.6), slow score 5.8 / 6.5, noise 183 / 190 (84 heads 14.55 / 14.53, HX1017 13.86), 208 heads differ. (17,28) and (10,12) keep HX1017's 2 bits in both, so neither head can decide the test. First build kept as A9_first / B9_first, not run. Forecasts unchanged: A - B closed +10, right +6.

## Step 9f: the same test for the FORGETTING account itself (frozen 2026-12-24 09:27, before any run of C9 / D9 and before A9 / B9 are scored; partner p7)
A9 - B9 rests to 86 % on heads above 2 bits (weakened writes): it judges the summed-effect calculation, not the reason HX1017 beats DB7 (heads that forget at 2 bits). New pair (code/mk194t.py go): bytes of HX1017, same number of heads at each width; the summed effect of the 2-bit heads is +5.0 (C9: the brake heads forget) against -0.9 points (D9: other heads forget, the brake heads keep their memory); summed effect of all other heads equal (-1.1, -1.0); noise per depth quarter within 3 % between them and 5 % of HX1017's own quarter, in the 84 heads equal (14.52, 14.56); score of 'slowest heads forget' equal (5.97 both), so that rule predicts a tie.
Run: as step 9d. PREDICTED if closed(C9) - closed(D9) has its CI above 0 and is >= +5; REFUTED if its CI is below +5; then the user is told that the forgetting account does not explain the plan in the real codec.
Use: right answers per attempt C9 - D9, CI above 0. Forecast: closed +10, right +6; D9 near DB7 (34-38), C9 near HX1017 (45-50).
Step 9d (A9 / B9) keeps its frozen rule but is read as a test of the calculation for weakened writes.

## Step 15: first test of a solution: the ROOM left for bit allocation once forgetting is set on purpose (frozen 2026-12-24 09:50, before any scored output; user 09:29 'propose the solution too'; process/consults/1224-0935-solution, process/prior/k1)
Forgetting as published (2612.29580, slowest 10 % of heads, factor not given there): decay 5 % per generated token in the 77 heads, no bytes, code/dec194.py, the same in both arms. EEf = exact state, RSRf = the 7 MB plan HX1017 (codec of its record, 'rsr'). Items: 88 MATH + 546 ZebraLogic, KV 3 bit, cap 16,384, one seed, paired with the recorded runs without it (EE, RSR). Runs on Slurm RTX PRO 6000 (gs14 was free for minutes only: balatro took all 8 GPUs back at 09:47).
Read: right answers. ROOM = EEf - RSRf. NO ROOM for state bit allocation if its CI is below +2; ROOM if CI above 0 and >= +2; else open.
 HARM on puzzles if EEf - EE on ZebraLogic has its CI below 0: then forgetting must wait or be chosen by head.
 Also RSRf - RSR: what the published idea gives our best plan for free.
Forecast: MATH EEf +8, RSRf +4; ZebraLogic EEf -2, RSRf -2; ROOM +2, open. Budget 16 x 0.35 = 5.6 GPU-h.
Amendment to step 15 (12-24 09:52, before any scored output; review 1224-0945, B1, D2): what dec194.py does is OUR FIXED DECAY (5 % per token off the gate of the 77 slowest heads), not the published head-scaled decay and not arm S77 (which spares the 8-write queue); it is named so. Before scoring: the change of the readout against S77's law on identical writes, and the achieved retention per head in both arms (the 7 MB plan already forgets in 2-bit heads: double forgetting could hurt it, so only 'under 2 points' is safe to read from ROOM). Four cells, not two: FP16 / 7 MB state x KV 3 / 2 bit, per task, right answers also split at 9,728 tokens. NO ROOM must hold on each task. Runs after step 16.

## Step 16: does forgetting rescue DB7 at UNCHANGED widths in the real codec? (frozen 2026-12-24 09:56, before any output; review 1224-0945 D1)
Prefixes, samples, 1,024 free tokens of step 13 (44 maths prompts x 4). Real codec, DB7 + rsr: D0 unchanged; D22 = HX1017's own 22 heads lose a(HX1017) - a(DB7) more old content per write (column scales of the stored matrix, queue untouched, no bytes); D22c = the same amounts in control heads (same layer, nearest native memory, >2 bit in DB7; 6 of them among the 77 slowest and longer-lived in the median, 180 against 86 writes, so the control is not handicapped by the published rule). Reference HX = HX1017 + rsr. code/res194.py, mk194u.py.
Check first (smoke, 12 rows): realised extra loss within 25 % of the asked one in the 22 / control heads, rest of the error not up by more than 10 %, else no reading.
 RESCUE if closed(D22) - closed(D0) and closed(D22) - closed(D22c) both have CI above 0. Share of the gap = (D22 - D0) / (HX - D0). NOT if D22 - D0 has its CI below +5: then write precision, not forgetting, carries DB7's lack in the real codec.
Forecast: D0 9, D22 21, D22c 13, HX 22. Budget 1.2 GPU-h. After RESCUE: free runs, right answers.

## Step 17: the model card's presence penalty, and the original weights (frozen 2026-12-24 09:56, before any output; user question 09:53; Codex process/consults/1224-0955-presence/answer.md)
200 development prompts (160 maths, 40 structured), first seed set, cap 16,384 unchanged. New: W4 exact state / HX1017 / DB7 with penalty 1.5 (code/pen194.py; generated tokens only, once per id); ORIGINAL BF16 weights, exact state, penalty 0 and 1.5. Zero runs of W4 are on file (same seeds).
Primary: change of right answers HX1017 - DB7 from 0 to 1.5. Prompt bootstrap: SAMPLER MATTERS if its CI excludes 0 and the change is >= 5 points; ROBUST if the CI is inside +-5; else more seeds before a claim. Also: right, unfinished, broken answers, per arm; W4 against original weights (unfinished).
Use: 1.5 becomes a second reported condition for the goal if right answers rise in the 7 MB arms with CI above 0 and no task falls; the records at 0 stay. Whatever the result, the cause question keeps its own condition (0).
Forecast: unfinished on maths, original weights 45, W4 exact 69 -> 35 with 1.5, HX1017 65 -> 32, DB7 78 -> 42; gap in right answers halves. Budget 5 x 1.0 = 5 GPU-h.

## Step 18: why does C9 stay 11 points below HX1017? (frozen 2026-12-24 10:00, before any output; agreed with Codex, process/consults/1224-1000-c9/answer.md)
C9 (summed effect +3.9) should have equalled HX1017 (+3.6): 36.2 against 47.2 closed. Exact state + the FULL mean write law of C9 (a, b, c; no rounding noise), 200 prompts x 2 seeds; the same arm of HX1017 is on file (LH 44.5; DB7's LD 35.0: both within 3 points of the real codec). LC9's law is put together from the measured plans (HX1017, DB7, W5S), not measured inside C9.
Contrast R = 11.0 - [closed(LH) - closed(LC9)], prompt bootstrap over all four arms.
 NOISE (the rounding rest hits heads where it hurts, though its sum is matched) if R > 5.5 with CI above 0. MEAN LAW (the effects do not add up, or E was fitted to its 74 texts) if LH - LC9 > 5.5 with CI above 0. Else open.
Limit: the law was too harsh for the W plans (LW 16.8 against 30.8 real), so a LC9 far below 36 is not read as MEAN LAW.
Forecast: LC9 41 (gap 3.5): NOISE. Then LD9. Budget 1.4 GPU-h.

## Step 19: which part of C9's mean law takes the closing away? (frozen 2026-12-24 10:23, after step 18: MEAN LAW, LH - LC9 +13.2 [9.2, 17.8], noise contrast -2.2 [-8.0, 3.2])
The law has two parts: old content is lost (a; helps closing), writes land too weakly (b, c; 3-4 bit heads). HX1017: both 44.5, forgetting alone LHa (on file, E-0192). LC9a = exact state + only C9's forgetting. 200 prompts x 2.
 WEAK WRITES (C9 forgets as well as HX1017 but pays more for weak writes) if |LHa - LC9a| CI upper bound < 7 and LC9a - LC9 is larger than LHa - LH with CI above 0. FORGETTING DOES NOT ADD UP if LHa - LC9a > 5.5 with CI above 0. Else open.
Forecast: LC9a 54, i.e. WEAK WRITES (E-0192: curing weak writes gave W5S +14; C9 takes 102 heads from W5S). My step 18 forecast (noise) was wrong. Budget 1.4.

## Step 20: DB7 + forgetting at unchanged widths, natural run (frozen 2026-12-24 10:23, after step 16, OPEN: D22 - D22c +10.2 [2.8, 18.8], D22 - D0 +5.1 [-1.1, 11.9], HX - D0 +5.7 [-1.1, 12.5])
Step 16 shows no clear gap between DB7 and HX1017 from the same prefix, so DB7's lack is mostly made earlier. Real codec, DB7 + D22, 200 prompts x 2, against DBR (33.8 / 13.4) and RSR (47.2 / 21.2).
 USEFUL if closed and right both rise with CI above 0. NOT if closed has its CI below +5. If USEFUL: the control heads D22c next. Forecast closed +7, right +4. Budget 1.4.
Amendment to step 19 (12-24 10:25, no output of LC9a read; Codex process/consults/1224-1025-meanlaw): the reference on file is LHa 49.8 closed (I had 58 in mind, that is LUa), LH 44.5; my forecast for LC9a becomes 46. The rule's 5.5 and 7 overlap: the reading is the joint bootstrap split of 13.2 into the forgetting part (LHa - LC9a) and the rest (weak writes and interactions); a part is named the main one only if it is over half with CI above 0.
Step 19b: exact's maths texts (p_long, 160) replayed under LH and LC9: forced difference of the closing chance. Step 9 predicted about 0 between HX1017 and C9. GRADIENT AT FAULT if LH - LC9 on the same texts is over 5 points with CI above 0; else the gap is made through the text (slower or other progress), then cross-reading as in step 12. Budget 1.4.
Step 21 (after 19): C9 at unchanged widths with the known compensation of weak writes, real codec, against C9 and HX1017, by right answers.

## Step 21: are weak writes the second factor in the REAL codec? (frozen 12-24 10:25, before output of 19, 19b, 21)
Why needed: a law arm that agrees with the codec can agree by chance (DB7: law 35.0, codec 33.8, yet curing its weak writes gave 33.2). So the mean-law verdict of step 18 has to survive a cure. C9, widths and forgetting unchanged, weak writes compensated (constants of HX1017_u2 / DB7_u1 / W5S_u2 by head). On file: HX1017 cured 50.8 / 25.9, W5S cured 45.0 / 21.2 (uncured 30.8), C9 36.2 / 14.7. 200 prompts x 2.
 SECOND FACTOR if C9u - C9 >= +5.5 closed (half the gap) with CI above 0. NOT if its CI is below +5.5. Use: right answers C9u - C9 CI above 0; C9u against HX1017.
Forecast: C9u 47 / 22. Budget 1.5 GPU-h.
Amendment to steps 19b and 21 (12-24 10:28, no output of either read; partner p8, both points taken): step 21 is judged by the change of the GAP, (C9u - C9) - (HX1017 cured - HX1017) (the cure also gives HX1017 +3.5): SECOND FACTOR if that is >= +5.5 closed with CI above 0; NOT if its CI is below +5.5; forecast +7. Same for right answers (reported). Step 19b: a large same-text gap means the gradient is at fault; a small one leaves the cause open until LH's and LC9's own texts are cross-read with step 12's calibration.
Step 17: 'original' = original weights and state but KV at 3 bit: one more arm with an uncompressed KV cache is needed to answer the user's question.

Amendment to step 17 (12-24 10:40, first seed set read): change of right answers HX1017 - DB7 from penalty 0 to 1.5 = -8.75 [-17.5, 0.0]: the CI touches 0 and is not inside +-5, so the frozen rule asks for more seeds. Second seed set (1a, 1b) for W4 HX1017, DB7, exact at 1.5; zero runs are on file. Verdict by the same rule on the per-prompt mean of both seed sets, read once, no third set.

## Step 22: which of the 32 heads make the forgetting gap between HX1017 and C9? (frozen 12-24 10:50, before any output; Codex process/consults/1224-1050-forget32 chose the same cross blind)
Step 19: exact state + forgetting only: HX1017 (LHa) 49.8, C9 (LC9a) 42.2, exact 43.8. Same 403 forgetting heads; P = 16 heads only HX1017 lets forget (4 of the 22), N = 16 only C9 lets forget. New arms (mk194x.py): L00 neither, LPN both, LP4 = LC9a + the 4 of the 22. 200 prompts x 2 seeds each.
Effect of P = mean of (LHa - L00) and (LPN - LC9a); of N = mean of (LC9a - L00) and (LPN - LHa); interaction = LPN - LHa - LC9a + L00. Joint prompt bootstrap, closed; right answers reported.
 MISSING GOOD FORGETTING if P >= +3.75 with CI above 0. HARMFUL FORGETTING if N <= -3.75 with CI below 0. Both can hold. SET EFFECT if the interaction's CI excludes 0. The 22 rule holds inside C9 if LP4 - LC9a has its CI above 0. Forecast: P +5, N -3, interaction 0, LP4 +4. Budget 4.2 GPU-h.

## Step 23: is HX1017's lead over DB7 its forgetting? Set the forgetting of both to the same, in the real codec (frozen 12-24 10:50, before any output)
Causal test by equalising the cause: HF = HX1017, DF = DB7, both with the 77 slowest heads (published rule, 2612.29580) brought to a loss of old content of 5 % per write in all (own loss + extra scale, res194b.py, no bytes, widths unchanged). 200 prompts x 2, against RSR 47.2 / 21.2 and DBR 33.8 / 13.4 (gap 13.5 closed, 7.8 right). Smoke with the realised-loss check first or beside.
 THE LEAD IS MISSING FORGETTING if (HF - DF) - (RSR - DBR) <= -6.75 closed with CI below 0. NOT if its CI is above -6.75. Limit: a ceiling can shrink a gap too, so the same change is given in log odds and in right answers.
 SOLUTION ROOM: HF - RSR closed and right, CI above 0; and HF against S77 (exact state, 61.2 / 33.1): what is left is the price of low bits once forgetting is set on purpose, i.e. what a bit plan still has to win.
 Forecast: HF 58 / 29, DF 48 / 23: gap 10, change -3.5: NOT (DB7's write errors stay). Budget 2.8 GPU-h.

## Step 24: an accuracy-free rule for WHICH heads forget (frozen 12-24 11:15, before any output; Codex process/consults/1224-1115-rule, taken as proposed)
E77 (mk194z.py) = the 77 heads of largest E on the 48 random texts, 5 % loss of old content per write, exact state, nothing else; against S77 (published rule: slowest 10 %, same number and dose, on file 61.2 / 33.1) and exact 43.8 / 20.0. 24 heads are shared. 200 prompts x 2, no other count or score will be tried after the output.
 OUR SELECTION BEATS THE PUBLISHED ONE only if right answers E77 - S77 have their CI above 0 and closed rises too. Otherwise no claim; if E77 - exact has its CI above 0 the estimate E is a working selector, no better than memory length. Forecast: E77 63 / 34, tie with S77. Budget 1.4.

## Step 25: do both causes together order two UNSEEN plans? (frozen 12-24 11:15, before any output)
Step 21: C9 cured 51.2 / 27.5 = HX1017 cured 50.8 / 25.9. C9 was built without accuracy so that the brake heads forget; D9 is its twin in everything (bytes, widths count, noise, slow score) except that they remember. Uncured C9 - D9 was +4.0 [0.5, 7.5]: weak writes covered it. D9u = D9 with the same compensation, widths unchanged, 200 x 2.
 BOTH CAUSES HOLD ON UNSEEN PLANS if C9u - D9u >= +5 closed with CI above 0 and right answers CI above 0. FORGETTING IS NOT NEEDED once writes are cured if the CI is below +5: then DB7's case stays special and the account is one-sided. Forecast +9 / +6. Budget 1.4.

Amendment to step 23 (12-24 11:31, no output of HF / DF read; partner p9, taken): the 77 slowest heads share ONE head with the 22 of step 20, so in HF / DF the 22 still forget in HX1017 (4.8 % per write) and not in DB7. The arms do NOT set equal the cause that step 20 found. The verdict 'the lead is / is not missing forgetting' is withdrawn; step 23 is read only as a test of a remedy (HF - RSR, DF - DBR, room left to S77) and whether the published remedy substitutes for the 22 in DB7 (change of the gap, no cause named).
Amendment to step 25 (12-24 11:31, no output of D9u read; partner p9, taken): the compensation may move forgetting too. Laws before / after are refitted (law194.py). On file at unchanged widths: HX1017 a sum -19.9 -> -21.7, b median -.062 -> -.001 (forgetting heads a median -.042 -> -.045); DB7 -22.5 -> -23.3; W5S forgetting heads -13.9 -> -14.9: forgetting stays (slightly more), weak writes go. C9, D9 are being measured (run194l.sh). C9u - D9u is read as a contrast of forgetting only if a in the 22 stays apart by at least half of the uncured difference, and b, c medians are within .03 of 0 in both.

## Step 26: does the remedy hurt puzzles? (frozen 12-24 11:37, before any output; replaces the first cell of step 15: same items, but the forgetting whose realised loss was measured in this codec, r252, which answers review B1)
HF = HX1017 7 MB, KV 3 bit + 5 % loss of old content in the 77 slowest heads, on the 88 MATH + 546 ZebraLogic items, cap 16,384, seeds of the record RSR (89.6 right in all; MATH 86.4 over three seeds). Paired by item, one seed.
 HARM on puzzles if ZebraLogic HF - RSR (right) has its CI below 0: then these heads must keep their memory there, and WHICH heads forget has to be chosen with that price. SAFE if the CI's lower bound is above -2. Else open. MATH: gain if CI above 0. Reported: cut at the cap, unparsed, wrong finished, tokens.
 Forecast: ZebraLogic -2 [-4, 0], MATH +4. Budget 8 x 0.35 = 2.8.

## Step 27: is the cure of C9 a cure of WEAK WRITES or of three heads? (frozen 12-24 11:53, before any output)
Laws of C9 before / after the cure (law194.py): weak writes gone everywhere (b median -.060 -> -.001), but forgetting is not left alone: in (8,28), (9,18), (0,31), 2 bits, own memory 1.2 to 1.5 writes, the coefficient a on the old matrix goes -.07, -.09, -.12 -> -.52, -.44, -.39 (HX1017 cured -.41, -.37, -.39). The same three are the largest differences between LUa (58.2) and LHa (49.8). C9u 51.2 against the law arm LC9a 42.2 is the contradiction they could explain. Partner p9 asked for exactly this split.
C9v = C9 cured in all heads but these three; C9t = cured in these three only. Real codec, 200 x 2.
 WEAK WRITES ARE THE SECOND CAUSE if C9v - C9 >= +7.5 (half of 15.0) closed with CI above 0. THREE HEADS if C9t - C9 >= +7.5 with CI above 0 and C9v - C9 is not. Both, or neither alone (interaction = C9u - C9v - C9t + C9): said so. Right answers reported.
 Forecast: C9v +7, C9t +5. Budget 2.8. Step 21's and 25's words 'weak writes' are suspended until then.

## Step 28: does the forgetting that makes the PLAN good hurt puzzles as the 77 slowest heads do? (frozen 12-24 11:58, before any output; after step 26: ZebraLogic HF - RSR -12.5 [-15.8, -9.2])
D22 = DB7 7 MB, widths unchanged + HX1017's loss of old content in its 22 heads (res194.py, as step 20), on the same 634 items, against DBR (84.2 ZebraLogic, 68.2 MATH) and RSR (90.1, 86.4). One seed, paired.
 THE 22 ARE SAFE if ZebraLogic D22 - DBR has its lower bound above -2, and THE CAUSE HOLDS ON THE BENCHMARK if MATH or pooled D22 - DBR has its CI above 0. HARM if ZebraLogic has its CI below 0: then HX1017's lead on puzzles has another source. Else open.
 Forecast: ZebraLogic +2 [-1, 5], MATH +12. Budget 2.8.

## Step 29: is the puzzle harm of forgetting the loss of the PROMPT or of the model's own work? (frozen 12-24 12:02, before any output; Codex blind process/consults/1224-1200-puzzleharm holds instruction loss, rival = lost deductions)
Exact state, the 77 slowest heads lose 5 % of old content per write, by source (the loss is linear in the source; shadow state, lin194s.py): PA everything; PG only what the model's own tokens wrote, the prompt's part kept in full; PP only the prompt's part. Items: 200 random ZebraLogic (rng 0) + 88 MATH of step 26 (PP: puzzles only), one seed, paired by item with EE (FP16 state).
 Needs the harm first: ZebraLogic right PA - EE with CI below 0; if not, the harm needs the low-bit codec and the same split is made there.
 PROMPT LOSS if PG - PA >= half of EE - PA with CI above 0 (ZebraLogic right). OWN WORK if PP - EE has its CI above -5 and PG - PA is under a quarter of EE - PA. Else both, sizes reported. Delivery failures (ended inside the thinking, broken format, cut) reported per arm.
 IT IS ALSO THE SOLUTION'S FORM (forget the old thinking, keep the prompt) only if PG also keeps the maths gain: MATH cut-at-cap PG - PA with upper bound below +8.
 Forecast ZebraLogic right: PA -10, PG -3, PP -6 against EE; MATH PG = PA. Budget 3.6.

## Step 30: do the heads that act on closing (E77) harm puzzles as the slowest ones do, and does keeping the prompt help there? (frozen 12-24 12:06, before any output of steps 28, 29, 30; after step 24: E77 beats S77 on maths)
As step 29 with the 77 heads of largest E: EA everything, EG the model's own tokens only; same 288 items, exact state.
 E77 IS A SAFER CHOICE if ZebraLogic right EA - PA has its CI above 0; WORSE if below 0. PROMPT PROTECTION WORKS HERE if EG - EA has its CI above 0 on ZebraLogic. A SOLUTION in the exact state = an arm among PA, PG, EA, EG with ZebraLogic right against EE of lower bound above -5 AND MATH right against EE with CI above 0; if none, forgetting at this dose is not a solution and the retention price must be measured per head (Codex's score).
 Forecast ZebraLogic right against EE: EA -20, EG -8; MATH EA +8. Budget 2.4.

## Step 31: do both causes together hold on the BENCHMARK, puzzles included? (frozen 12-24 12:15, before any output; after step 27: weak writes are the second cause)
C9u = plan C9 (brake heads forget; built without accuracy, but with HX1017's number of heads at each width) with weak writes compensated; HC = HX1017 with the same compensation. Real codec, 7 MB, 634 items of step 26, one seed, paired by item with RSR (HX1017 as deployed: 89.6; MATH 86.4, ZebraLogic 90.1).
 THE CAUSE BUILDS A PLAN AS GOOD if C9u - RSR pooled has its lower bound above -3 and ZebraLogic's above -4. FAILS ON PUZZLES if ZebraLogic C9u - RSR has its CI below 0: then a third condition (what puzzles need remembered) is missing. HC - RSR = what curing the writes does on the benchmark; C9u - HC = the plan alone.
 Forecast: C9u ZebraLogic -5, MATH +2; HC ZebraLogic +1, MATH +4. Budget 5.6.

## Step 32: is the harm made while the ANSWER is written? (frozen 12-24 12:28, after EA / EG of step 30 and their texts were read, before PA / PG / PP and before any output here)
Read: E77 makes MATH 96.6 with 2,323 tokens and ZebraLogic 50.5 (EE 96.5); keeping the prompt does not help (EG 48.5). 63 of the 90 finished failures of EA write an answer without the "solution" key, 14 more have all cells right in broken JSON: the model ends the string / object too early, as it ends the thinking early. Hypothesis: these heads hold 'something is still open'; losing it helps in the thinking, where work is redone, and harms in the answer, where the structure is really open.
ET / PT = the loss (E77 / S77) acts only until </think>, nothing is lost after it; 200 NEW puzzles + 88 MATH, exact state; EB = E77 throughout on the new puzzles.
 ANSWER PHASE if ET - EB >= half of EE - EB with CI above 0 (ZebraLogic right). SOLUTION in the exact state if for ET or PT ZebraLogic right against EE has its lower bound above -5 AND MATH its CI above 0. If ET - EB is under a quarter: the harm is in the thinking (lost deductions).
 Forecast ZebraLogic: EB 50, ET 80, PT 90; MATH ET 96. Budget 2.8.

Amendment to step 32 (12-24 12:35, no output read; partner p10, taken): switching the loss off at </think> cannot bring back what was already lost, so a small ET - EB does NOT show lost deductions; the verdict 'harm is in the thinking (lost deductions)' is withdrawn, the reading then is 'not undone by protecting the answer phase', and the failed prefixes are replayed with the exact state up to the end of the reasoning string ("solution" against closing the object).

## Step 33: does the cured law explain the cure? (frozen 12-24 12:35, before any output; partner p10 point 1)
On file at fixed forgetting (a of C9): with weak writes 31.2 closed (LC9), without 42.2 (LC9a): b, c alone +11.0 [7.0, 15.2] closed, +7.8 [3.9, 12.2] right. So weak writes are a cost of their own in the exact-law model. Open is the second half: the cure also moved the forgetting (a) of 32 other heads.
LC9v = exact state + the full measured law of the cured codec (a, b, c of C9u), the three fast heads as in C9; 200 x 2; against LC9a (a of C9, no weak writes) and the real codec C9v (50.0 / 26.6).
 THE MOVED FORGETTING ADDS if LC9v - LC9a has its CI above 0 (closed); then 'weak writes' is credited with b, c only (+11.0) and the rest goes to forgetting. MEAN LAW MISSES PART if LC9v is below C9v by 5 or more with CI below 0: the change of the noise helps too. Forecast LC9v 46. Budget 1.4.

## Step 34: the twin on the benchmark (frozen 12-24 12:40, before any output; after C9u of step 31: 91.3 of 634 right against 89.6, HC not read)
D9u = the plan of the same bytes, the same number of heads at each width and the same writing strength as C9u, but its brake heads remember. Same 634 items, one seed. Needed because C9 took HX1017's width counts: if D9u is as good, the counts and the cure, not the choice of heads, make C9u good on the benchmark.
 THE CHOICE OF HEADS DECIDES if pooled C9u - D9u has its CI above 0; ON PUZZLES TOO if ZebraLogic's has. NOT SHOWN otherwise. Forecast MATH +14, ZebraLogic +4. Budget 2.8.

## Step 36: the solution at 7 MB (frozen 12-24 12:53, before any output; after step 32 met its rule for the slowest heads in the exact state and step 31 gave HC 92.7)
HX1017 at 7 MB, weak writes compensated (HC) + loss of old content brought to 5 % per write only until </think>, no state bytes: HPT = the 77 slowest heads (published choice), HET = the 77 of largest E (ours). 634 benchmark items, and the 200 development prompts x 2 (long maths, where finishing is hard). Reference HC.
 WORKS AT 7 MB if ZebraLogic X - HC has its lower bound above -3 AND right answers on the development maths X - HC have their CI above 0. Tokens reported. OUR CHOICE BEATS THE PUBLISHED ONE only if HET - HPT has its CI above 0 on development maths with ZebraLogic's lower bound above -3.
 Forecast: ZebraLogic HPT 0, HET -4; development right HC 26 -> HPT 33, HET 42; MATH HPT 95, HET 98. Budget 8.4 (5.6 benchmark, 2.8 development).

## Step 35: one end rule for all arms (frozen 12-24 12:53, before any output)
Texts that emit the end token <|im_end|> while the thinking is still open get </think> in its place and go on (same state, same seed), in EVERY arm (RSR, D22, HC, C9u, D9u, ET, PT, HPT, HET; EE has none), then graded on the text after </think> only. This is a decoding rule, not a method; it takes away the grader's exception for texts without </think>. Results are given with and without it.

## Step 37: the other published rival, all decays doubled (2611.40077) (frozen 12-24 12:57, before any output)
K2 = exact state, log decay of all 768 heads times 2 at every generated token; the 200 puzzles + 88 MATH of step 32 (against EE, ET, PT) and the 200 development prompts x 2 (against EX, S77, E77). Asked by prior k8 before any claim of a method.
 K2 IS ENOUGH if ZebraLogic K2 - EE has its lower bound above -5 and development right K2 - S77 its lower bound above -3: then selecting heads and switching off for the answer buy nothing here and no method is claimed. Forecast: development 28 right, ZebraLogic -3, MATH 91. Budget 2.4.

## Step 38: why does the cured law close so much more? (frozen 12-24 13:18, after LC9v was read: 68.2 closed / 37.5 right against LC9a 42.2 / 19.4 and the real codec C9v 50.0 / 26.6; before any output here)
LC9v differs from LC9a in three things at once: a after the cure instead of before; the small b, c left after the cure (14 heads with b > .1) instead of 0; and a MEASURED in C9 instead of borrowed from the plans whose widths it took. 2 x 2 in the exact state with measured a only: LMa0 (a as deployed, b = c = 0), LVa0 (a cured, 0), LMar (a as deployed, b, c rest), LC9v on file. 200 x 2.
 THE CURE WORKS THROUGH FORGETTING if the mean effect of a (V - M) is >= 10 closed with CI above 0; THROUGH THE WRITES' REST if the mean effect of b, c (r - 0) is; BORROWED LAW AT FAULT if LMa0 - LC9a is >= 10 with CI above 0 (then steps 19, 22 and the +11.0 of LC9a - LC9 need the measured law). More than one: all said.
 Forecast: V - M +8, r - 0 +8, LMa0 - LC9a +8. Budget 4.2.

Amendment to step 38 (12-24 13:36, no output of step 38 read; partner p11 point 2, taken): fifth arm LMau = the full MEASURED law of C9 as deployed (a, b, c, unclipped). UNTREATED WEAK WRITES COST if LMa0 - LMau >= 7.5 closed with CI above 0 (and LMar - LMau likewise); if its CI holds 0 the +11.0 of LC9a - LC9 came from the borrowed, clipped law and is withdrawn. Forecast +11. Budget 1.4.

## Step 39: do the causes ALONE build the plan, with nothing borrowed from HX1017? (first part frozen 12-24 13:47, before any output; Codex blind: process/consults/1224-1400-freeplan)
C9 took from HX1017 its number of heads at each width, its noise in each quarter of the depth and in 84 heads, and only widths some known plan gives the head. New plan F: every head may take 2, 3, 4, 6 or 8 bits; law and rounding rest measured for all 768 x 5 options by five uniform-width replays (as deployed and compensated); no count, no protected head, no depth quota.
39a, control first: DB7u = the published gradient plan (GGA+PW costs, DP) with the same compensation, 634 benchmark items, one seed, end rule of step 35.
 THE CURE IS ENOUGH (which plan matters only for the uncured codec) if DB7u - HC has its lower bound above -2 pooled. PLACEMENT STILL MATTERS if HC - DB7u has its CI above 0. Forecast: DB7u 87 (DBR 82.2, HC 93.8). Budget 2.8.
39b, laws: uniform maps U2, U3, U4, U6, U8, 48 texts of step 10b, as deployed, then compensated. Budget 3. The rule of F (objective, noise bound) is frozen after 39b and before any accuracy of F; its law is replayed once assembled.

## Step 40: two numbers, one new plan, UNCURED (frozen 12-24 13:50, before any run of F0 / S0)
Found post hoc (eq39.py), eight equal-byte plans, development maths, uncured codec. Two accuracy-free numbers of a plan: damage = published gradient cost Eq. 8 of its widths; E = summed gradient effect of its forgetting on the closing chance (points). Closed %: HX1017 47.2 (damage 5.4, E of the 2-bit heads +3.8), HG7 45.8 (6.4, +3.0), A9 41.0 (23.8, +4.8), B9 39.8 (28.7, +4.0), C9 36.2 (29.0, +5.0); DB7 33.8 (1.9, +0.2), D9 32.2 (8.2, -0.9), W5S 30.8 (54.6, +0.2). Every plan with E above +3 is above every plan with E near 0, and inside both groups damage orders the plans. HX1017 is the only one of high E with small damage: the candidate answer to 'why the best'. Eight points and a rule read off them: worth nothing until it predicts.
Prediction test: F0 = largest E with damage at most 1.5 times the least attainable (1.87 at 7 MB), bytes <= HX1017's, no width count, no depth quota, no protected head; options so far only the widths of HX1017, DB7, W5S (E is known there; the full table comes with 39b). S0 = the same bound, but the slowest heads forget most (rule of 2612.29580) in place of E. Real codec, uncured, 200 x 2 development prompts; F0 also on the 634 benchmark items.
 THE ACCOUNT BUILDS HX1017'S EQUAL if closed and right F0 - RSR have their lower bounds above -3 on development AND F0 - RSR on the benchmark (end rule) has its lower bound above -2. BETTER if a CI is above 0. REFUTED if F0 - RSR closed has its CI below 0 or F0 - DBR closed is not above 0. OUR E IS NEEDED if F0 - S0 closed has its CI above 0. Forecast: F0 closed 50, right 23, benchmark 90; S0 44. Budget 5.6.
Amendment to step 40 (2026-12-24 13:52, no output of F0 / S0; Codex process/consults/1224-1355-twonumbers, taken): F0's options and, where plans share a width, its E come from HX1017, so F0 is a recombination. F1 = the same objective, factor 1.5, byte ceiling and rules with the full uniform-width table of 39b (3,840 options, nothing from HX1017). F1, not F0, decides 'the causes alone build it'; built before F0's accuracy is read if 39b is in by then, and unchanged by F0's result in any case. S0 has E +4.6 itself: F0 - S0 is a small contrast.
F1 fixed in code before its inputs exist and before any F0 output is read (12-24 14:10, code/mk39.py): options 768 x 5 from uniform maps, E on the same 80 texts and weights as before, damage Eq. 8 at most 1.5 x the least, bytes at most the 7 MB cap 6,998,368. Runs: F1 uncured, development 200 x 2 and benchmark 634, against RSR by the rules of step 40; F1R = F1's widths dealt to random heads (seed 0), development only: PLACEMENT is shown if F1 - F1R closed and right have CIs above 0. F1u (cured) on the benchmark only if F1 passes.

## Step 41: which heads make the cure's +24.9? (frozen 12-24 14:24, before any output; after step 38 and who38.py)
The cured and the deployed forgetting differ little: summed loss per write -19.7 -> -20.9, and nearly all of the change sits in 2-bit heads whose native memory is 1 to 3 writes ((16,4) -.025 -> -.093, (5,21) +.003 -> -.050, (1,10), (19,23), (21,6)); the slow heads (S77 1 % of the change) and the closing effect E (+0.00 to +0.03 predicted) say it should do nothing. Yet it gives +24.9 closed in the exact state. So a part of the cause lies where neither the published rule nor our E looks. Bisection at everything else fixed (exact state, a only, 200 x 2): KF = cured a in the heads of memory under 5, KS = in all others, K5 = in the five largest changes only, KN = only in heads whose a is above 0.
 FAST HEADS CARRY IT if KF - LMa0 >= 15 closed with CI above 0 and KS - LMa0 < 7.5; FEW HEADS if K5 - LMa0 >= 12.5 with CI above 0; REFILL (a head that is fed instead of eroded) if KN - LMa0 >= 12.5 with CI above 0. SPREAD if none. Forecast KF +20, KS +4, K5 +15, KN +8. Budget 5.6.
Wording fix (12-24 14:24, no output read): not 'nearly all of the change': heads of memory under 5 carry 41 % of it (-0.48 of -1.20), 547 other heads the rest; the largest single changes are the fast ones named above. Rules unchanged.
Amendment to step 41 (12-24 14:39, no output of step 41 read; partner p12 point 1, taken): KN (a > .002) misses the refill mechanism: a crosses from positive to not positive in 63 heads, 60 of them of memory over 40 (24 in S77), and KN holds two. Weighted by native memory the change sits in the slow heads (63.1 against 2.5 in heads of memory under 5); in S77 the median loss per native memory goes from 2 % to 16 %. My line 'hardly touches the slow heads' is withdrawn. New arms: KX = only the 61 omitted crossing heads cured, KC = all heads cured but the 63 crossing ones. REFILL if KX - LMa0 >= 12.5 closed with CI above 0; DISTRIBUTED if KC is and KX is not. Forecast KX +15, KC +10. Budget 2.8.
Amendment to step 39a (12-24 14:39; p12 point 2, taken): DB7u used first-pass constants, HC second-pass ones (median rest of b, c .0157 / .0146 against .0052 / .0026). DB7v = DB7 with a second pass, benchmark 634. The verdict 'placement still matters' STANDS if HC - DB7v (end rule) has its CI above 0; the gap is restated with DB7v. Forecast DB7v 86. Budget 2.8.
