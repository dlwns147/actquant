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
