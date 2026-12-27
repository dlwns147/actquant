# E-0198 plan (frozen 2026-12-26 18:5x, before any output)
**Why.** User 12-26: no more comparing of allocations; root cause and a solution. Accuracy on record (E-0197, 60 MB, natural): lowered when full (AL) 42.0, first blocks at 3 bit (PF) 39.5, last blocks at 3 bit, same bytes (PE) 30.2, all 2 bit (AS) 30.7. A law must say why PF is near AL and PE is not. "Damage adds up with time at low width" alone says the opposite: AL holds 3 bit everywhere for about 80 % of the text, PF does not, so AL should be far better than PF.

**Law to be tested.** damage = sum over later tokens t, over blocks b at the low width at t, of error(b) x read(t, b). Published in part: read x error (Geodesia-KV 2608.23599, RDKV 2605.08317), gradient x error (PM-KVQ 2505.18610), lowering when full (PM-KVQ), profiled order (Downshift 2612.18060). Not found published: a check that it orders static and lowered-when-full plans.

**Step 1, no accuracy, no new driver: does damage on a FIXED text show the order at all?** The 128 whole right texts of the exact state (E-0191 t96: 32 maths, 96 puzzles; thinking and answer), every token forced on the deployed path (E-0197/code/joint197.py, state HX1017 + its constants, signed 2-bit code). Texts of fewer than 16 blocks at their end are left out. Every text has its OWN cap with m = round(.42 N) blocks of N at 3 bit at its last token (E-0197's median share), so memory binds in the same way in every text. Arms: R3 all 3 bit (reference, over the cap), AS, PF first m, PM middle m (starts at (N - m) // 2), PE last m, AL lowered when full.
Same: text, state plan, constants, codes, batch. Differs: only which blocks hold 3 bit at each moment (and AL's second coding, 3 -> 2).
Measured per text against R3: loss of log p of the text's own tokens while thinking (main), and by thirds of the text; probability lost at sure answer tokens (slip) and change of log-odds of </think> at its place, beside it. Paired bootstrap over texts.
**Reading (read198.py), main measure:**
- FIXED TEXT SHOWS THE ORDER: PE - PF has its interval above 0 and |PF - AL| is under half of PE - PF. Then step 2.
- SUMMED DAMAGE IS NOT IT: PE - PF above 0 but PF - AL at least half of it. The law with plain adding over time is refuted as a price of accuracy; the thirds say when accuracy listens. No plan is derived from it.
- NOT SEEN: PE - PF not above 0. The first-block advantage is not damage at given text; it arises in the model's own continuation. The law is dropped as posed.
Forecast: the second (AL loses little until the last fifth of the text, PF from the start).
**Step 2, only after the first reading:** measure error(b) and read(t, b) on the same runs, fit nothing on PM; the law must predict PM's damage and the thirds of every arm, against (a) read mass alone, (b) position alone, (c) PM-KVQ's gradient x error. Only then a schedule is derived and tested once in accuracy.
**Limits.** Right texts of the exact state only, all of which end; one model; fixed text cannot show loops or a missing end. Bytes by ledger.
**Budget** step 1: 12 forced runs, about 3 GPU-h; 12 in all.

## Amended 2026-12-26 18:5x after partner p1, before any output (replaces step 1's texts, budget, arms and reading above)
1. Texts: the exact state's own continuations (KV 3 bit, step 93 of E-0194) on the 410 JUDGED prompts, with E-0197's cap (60,245,344 B) and width rules unchanged. My own-cap-per-text design made 107 of 109 texts reach pressure where 17 would, and set the budget from the text's future end. Drawn by seed: up to 32 each of maths / puzzles x finished (2,048 tokens or more) / still thinking at 8,192 (these reach pressure). Finished and unfinished are told apart. The rescaled-cap test is left for later, as a stress test only.
2. PM is dropped: the driver cannot store 2 -> 3 -> 2 (p1: the trailing 2-bit block is not written but is read). PF and PE have one change of width each.
3. Step 1 gives the DAMAGE, it does not compute the law (error x read), so it cannot refute it; that needs the read strength (step 2). Reading: for each of three measures (loss while thinking on all texts; slip at sure answer tokens and log-odds of </think> at its place on finished ones), 98.3 % intervals: ORDER SHOWN when PE - PF is above 0 and |PF - AL| under half of it. At least one shows it -> step 2 on THAT measure: error x read against position and gradient x error. None -> the next test is continuation: same prefix, free from a common point.
4. The accuracy order to be explained is itself uncertain: AL - PF natural +2.4 [-1.0, 5.9]; second seed running.
Forecast: thinking loss PF much worse than AL (AL is R3 until about 6,900 cached tokens); the order, if any, in slip.

## Amended 2026-12-26 18:5x after partner p2, before any output
The frozen reading stays; beside it three groups by the reference text's length, and the thinking loss split at AL's first lowering. Accuracy on record (AL / PF / PE right, p2's count): finished before pressure 26 texts 23 / 23 / 20, finished after pressure 19 texts 16 / 15 / 8, still thinking at 8,192 64 texts 8 / 5 / 6: the gap to be explained sits in the 19. An order that comes chiefly from the unfinished texts does not choose a measure: then the common-prefix continuation test comes next. PF's advantage before the lowering -> do early reads leave damage that lasts; mainly after it -> continued access to the protected early blocks. These prompts are judged ones: they may show the mechanism, a score is confirmed on independent calibration texts before it is relied on.

## Step 1b (frozen 2026-12-26 20:1x, before any output of it; after step 1 was read)
Seen post hoc in step 1: the loss while thinking (AL 10.2, PF 43.7, PE 125.2, AS 131.8 nat a text) lies on one line with the natural accuracy on record (42.0, 39.5, 30.2, 30.7): 43.35 - .0997 x loss, all four within 1 point. Four points, two numbers fitted. Held-out check: AP of E-0194 (last 1 to 3 LAYERS at 3 bit, about the same bytes), accuracy on file 28.5, not used. No new accuracy, no new plan.
HELD if AP - PF is above 0 and |AP - AS| is under half of AS - PF; else BROKEN (precision by layer lowers the loss but not the errors). It can fail: AP spends its bytes on the same kind of blocks as PF but in few layers. Forecast: AP loss 100 to 135.

## Step 1c: is there room above KV 3 bit at all? (frozen 2026-12-26 20:3x, before any output)
All losses so far are against KV 3 bit throughout, whose own damage is unknown. KV 4 bit throughout (KIVI, over the cap, a reference only, no plan) on the same 109 texts. Control: the same route at 3 bit repeats R3_1 bit for bit.
CAUTION: the texts were written under KV 3 bit, so R3 is favoured and the loss of 4 bit is a DISTANCE (about the KL between the two), not a sign that 4 bit is worse. 4 bit has about a fifth of 3 bit's squared rounding error, so the distance is close to that of 3 bit from exact KV.
Reading: distance under 15 nats a text (AL's is 10, AS's 132) -> on this measure at most about 1.5 points separate KV 3 bit from exact KV: with AL at 10 there is no room of 3 points for any KV allocation at 60 MB and 8,192 tokens; the KV line at this cap ends. Over 30 -> room is possible, and accuracy of KV 4 bit against 3 bit decides. Between: open. The scale of .1 point a nat is post hoc and needs step 1b to hold.
Forecast 15.

## Step 1c, amended 20:5x after partner p8 of E-0197, before any output of it: the fixed-text distance guides, it does NOT close the KV direction at this cap. The closing comparison is step 1d.
## Step 1d: how much could ANY KV allocation still give at 60 MB? (frozen 2026-12-26 20:5x, before any output)
N4 = KV 4 bit (KIVI) throughout, over the cap: a CEILING, no plan and no method. Against AL (lowered when full; AL and QL on record), same state plan and constants, items, two sampling seeds, 8,192 tokens, natural, end rule as in E-0197. Items: the 245 of the 410 that the uncompressed original has answered by 16,384 tokens in both runs (chosen by the original only); main group the 155 it answers by 8,192.
Differs: KV width at every moment (4 bit against 3, then partly 2), its code, batch size. Same: all else.
Reading, N4 - AL, right by 8,192, mean of two seeds an item, main group:
- ROOM: >= 3 points with the interval above 0 -> KV error does cost answers in time that more bits give back; then step 2 (which blocks, by read strength) has something to win, and the target size is known.
- NO ROOM: upper end under 3 -> no KV allocation can win 3 points at this cap and length; the KV line at 60 MB ends and is told so.
- OPEN else: told as such; no third seed. The 90 items of 8,192 to 16,384 and all 245 beside it.
LIMIT: 4 bit is not exact KV; the uncompressed original's own rate is not a ceiling for N4 (other weights, state).
Forecast +3 on the main group. Cost about 3 GPU-h.
On record already (for step 1d): E-0194 step 106, 634 easier development items, one seed, weak 2-bit code: KV lowered when full equals KV 3 bit throughout, which is over the cap. Left for the test: these hard items, two seeds, the strong code, and more bits than 3 (3 bit itself was never compared with a wider KV at this state plan). E-0197: AL 86.1 on the 155 items; the uncompressed original answers all 155 in time by construction, so its rate is no reference.

## Step 1d, amended 2026-12-26 21:1x after partner p4, before any grade of N4 (thresholds and reader unchanged; only what a verdict may be used for)
- N4 is a REFERENCE at uniform 4 bit, not a ceiling. On record (E-0194, 634 items): KV 3 bit throughout and lowering when full differ by -0.47 points in all but on 41 items (19 / 22), so more bits do not raise every item, and a selective plan above uniform 4 bit is not excluded by logic.
- NO ROOM then reads: storing KV more exactly everywhere is not worth 3 points at this cap; the KV line at 60 MB ends as a matter of PRIORITY (no loss of that size to explain), not as proof that no allocation can win.
- ROOM reads: KV error costs answers. Before any block is credited, uniform 3 bit (U3) on the 155 main items, same driver, card kind and batches as N4: N4 > U3 = the step 3 -> 4 pays; U3 > AL with N4 about U3 = the lowering to 2 bit is what costs. Run only after ROOM.

## Step 1e: where does the loss come from in the long class: 3 bit itself, or the lowering to 2 bit? (frozen 2026-12-26 22:2x, before any output; user: yes to it, as fast as possible)
On record: step 1d at an 8,192 cut, 90 items: KV 4 bit - lowered +10.0 [2.2, 18.3], exploratory; whenn.txt cannot tell 3 -> 4 bit from the lowering; review 1226-2145 (both reviewers) asks for this split and for a 16,384 budget. Left for the test: the split, at a budget the original fits.
Items: ALL items the uncompressed original has answered (whole answer, both runs) after 8,192 and by 16,384 tokens: 90 of the 410 hard ones + 93 of the 634 development ones (the review's 78 counted the close of the thinking) = 183. Two sampling seeds, cap 16,384, natural, state HX1017 + HX1017_u2 in all arms.
Arms, mean stored KV bits (exact window not counted): H4 = 4.00 throughout; H3 = 3.00 throughout; HL = 3.00, the oldest block to signed 2 bit when full, 2.31 at token 16,384 for EVERY item (so the byte cap differs by item; the lowering starts near .79 of the stored length). H4 and H3 are over HL's memory: references. No static prefix arm: this asks for the cause, not for the best allocation.
Differs: H4 - H3: KV width 4 / 3 and driver (bit-identical at 3 bit on one card, r5). H3 - HL: only the lowering; same driver, batches and card kind, so texts are equal up to the first lowering.
Reading, right by 16,384, mean of two seeds an item, 10,000 draws over items; each of A = H4 - H3 (error of 3 bit itself) and B = H3 - HL (cost of lowering): COSTS if >= 3 with the interval above 0; SMALL if the upper end < 3; else OPEN. Beside it, no verdict: C = H4 - HL; tokens to the answer censored at 16,384; the 90 and the 93 apart; B among texts that reach their first lowering.
B COSTS -> step 2 (which block, when). A COSTS -> the code, not the allocation. Both SMALL -> the KV line ends at this bit level as a priority. No third seed.
Forecast: A +2, B +3. Limit: texts that end before their first lowering cannot show B.
Cost about 9 to 12 GPU-h; 24 jobs at once to shorten the wall time.

## Step 1e, amended 22:2x after partner p5, before any output (no job had started)
Partner p5: on earlier uniform 3-bit runs only 41 of 186 attempts (22 %) live to their first lowering at 2.31 bits / 16,384; the others are the same text in H3 and HL by construction. So:
- NOW: H3 and H4 on all 183 x 2 (same batch k on the same card, side by side): A as frozen.
- HL is run only for the attempts whose H3 text reaches its first lowering, from that text (forced up to there), in one batch with the H3 continuation of the same attempts. B over all 366 = the exposed difference x their share; it is told together with the difference AMONG the exposed. B SMALL over all then says 'at this rule and length the lowering costs little', NOT 'lowering is harmless'.
- Harm of the lowering with full exposure comes free from the same H3 texts: on the 90 hard items H3 cut at 8,192 is the uniform 3-bit arm at step 1d's budget and seeds: N4 - H3(8K) and H3(8K) - AL split the +10.0 there (frozen reading: same words and thresholds as A and B; other card kinds than N4 / AL: last digits only). This answers 'which of the two' for the loss that was actually seen.

## Step 1e, amended 22:4x after partner p7, before any output was read
Reading (2) crosses card kinds (N4, AL on 48 GB cards; H3, H4 on H200). H4 against N4 at 8,192 on the 90 hard items is the control, with its discordant attempts. If N4 - H3 and H4 - H3 do not get the same word, H4 - H3 is the estimate for '3 bit itself' and the attribution to the lowering stays OPEN until matched H3 / AL runs. readh.py does this.

## Step 1e, amended 23:2x after partner p8, before any grade
H4 and N4 differ in card AND batch size (46 / 62). The attribution of the 8K loss to the lowering also needs the same word from (N4 - AL) - (H4 - H3); otherwise OPEN. Even then it is provisional: it assumes the shift is the same at both widths. The matched continuations HL / HC decide the lowering at 16K.

## Step 1e, amended 2026-12-27 00:3x after partner p9, before any grade
HC (3 bit kept, replayed) - H3 is reported as the control for the replay in another batch size; B = HC - HL only, never H3 - HL. Continuations that stop inside the thinking get the same end rule. Reader readx.py, grader grade198x.py.

## Step 2 (for E-0194 step 140, class N4), frozen 12-27 04:0x before any output of R; asked by the lead from review 1227-0345
On record: fixed texts, oldest blocks cost about .5 nats per 512 tokens a block at 2 bit, blocks after a prefix .15 (hist198.txt, post hoc, two arms). Published: mass x error a block with the same .9 decay (Geodesia-KV 2608.23599, assigned once, perplexity only), lowering when full (PM-KVQ), lowest priority first (Gossamer 2611.29497). No claim of ours; prior k2 GO / GO: unmeasured is only whether the ORDER earns right answers at identical bytes.
H: 4 > 3 > 2 bit, oldest block first (joint140h.py). R: the same ledger, number of blocks a width and moments at every token; the block lowered is the one with the least (decayed attention mass) x (relative squared error of this step on K + on V), summed over the 8 layers (joint140r.py). Differs from H in the order only.
Launch of R only after H, O and P are read (the lead's word). Reading, right by 5,120, items resampled over 2 seeds: R - H: ORDER PAYS if the interval is above 0, NOT if its upper end < +1.5, else OPEN. R - P: two whole methods, told beside it.
Limit known beforehand: all blocks are at 2 bit at about 5,065 written tokens in both, and only texts past about 2,500 tokens can differ; the originals of N4 end at 2K to 4K, so few texts carry the test. If H leaves under 5 points of room, R goes to N8 instead. Forecast R - H +0.5 on N4.

## Step 3 (N8, for E-0194 step 140), frozen 12-27 05:3x before any output of these arms
H on N8, seed 1 (200 items the original ends in 6K to 10K tokens, 12,288 new tokens), as asked by the lead; first lowering to 3 bit after about 6,340 written tokens, to 2 bit after 8,440.
C, a reference over the cap, no arm: KV 4 bit throughout, same items, seed, batch and driver (H with an unreachable limit; the same tokens as H until its first lowering). C - H = what ANY rule that lowers 4-bit KV can still win at this cap. Why: R - H was -0.5 [-4.5, 3.5] on N4 and CF - AL 0.0; before a KV allocation rule is thought of at all, the room must be known.
Reading (right by 12,288, items resampled, one seed): NO ROOM for a KV allocation rule if the upper end of C - H < +3; ROOM if its lower end > 0; else OPEN (second seed). Forecast C - H +2.

## Step 3b (second seed, PAIRED), frozen 12-27 before any output of it
Seed 1 (bounds: 10 texts still owe the end rule): C - H +6.0 to +7.0 [-1.0, 13.5] = OPEN. FAULT OF MINE in it: H ran on RTX 6000 Ada / PRO 6000 and C on PRO 6000 / L40S, so the two texts of an item part after about 17 tokens; "the same tokens as H until its first lowering" (step 3) did NOT hold. +4.0 of the difference is there before H lowers anything, i.e. it is chance of the draw. With the common part pooled (post hoc, readcond.py) the effect after the first lowering is +6.3 [-0.2, 13.0]; after the first 2-bit block +3.9 [-2.1, 10.2].
Now: seed 2 (parts 04 to 07), H_KK and C_KK in ONE job on ONE card, same batch. Check before reading: in every item the two texts are equal up to H's first lowering (or to the end when it comes first); a part that fails it is not read as paired.
Reading, right by 12,288, mean of the two seeds an item, items resampled, words and thresholds of step 3; the paired seed alone is told beside it. After two seeds no third: if OPEN, it is told as OPEN with its size.
If ROOM: the cause comes next, not a rule: which stage costs (3 bit, or 2 bit), read from the same fork (3 bit throughout from the same texts). If NO ROOM: the KV rule line ends at this cap.
Cost about 3 GPU-h.

## Step 3b READ (12-27 07:0x)
By the letter: ROOM, C - H +4.2 [0.2, 8.2] (mean of two seeds). I read it as "at most small": the paired seed, the only one whose texts are equal up to the lowering, has +1.5 [-3.0, 6.0]; with the chance before the lowering taken out of both seeds (post hoc) +3.9 [-0.2, 7.9]. This is the gain of KV 4 bit throughout, over the cap: a rule at the cap can win only a part. On record beside it (step 1e, 183 items of 8K to 16K): 4 -> 3 bit costs 1.3, lowering to 2.31 bit 0.5.
CHANGE to step 3b's "if ROOM: 3 bit throughout from the same texts": set aside for now. A loss of about 2 to 4 points split in two parts is below what 200 items x 2 can tell (interval half-width 4), and step 1e holds the split already. What can still change the decision is the length: below.

## Step 4 (N16, the longest class), frozen 12-27 before any output
Question: does the cost of lowering KV grow with length? (Corrected 07:1x before any output: with this kind of cap the lowering starts at the same share of the limit in every class: here to 3 bit after about 13,030 written tokens, to 2 bit after 17,130; it is NOT true that most of the text is lived at 2 bit.) If the room is not there, no KV rule can be worth building at this cap, at any length of the panels.
Items: panel140/N16.json, 200 the original ends in 12,288 to 20,480 tokens, limit 24,576 new tokens, cap a text = all KV at 2 bit at prompt + 24,576. Arms H and C (4 bit throughout, over the cap), seed 1, one job and one card a pair, 25 texts a batch, checks as in step 3b (pair.py).
Reading, right by 24,576, items resampled, words of step 3: NO ROOM if the upper end of C - H < +3; ROOM if the lower end > 0; else OPEN, then seed 2. Paired, so one seed is worth more than in step 3.
What follows: ROOM and at least +5 -> the cause on these texts (which stage, which tokens), then a rule from it; NO ROOM, or OPEN after two seeds under +5 -> the KV rule line ends, H is the KV part of the joint method, told to the user.
Forecast: C - H +4. Cost about 10 GPU-h a seed. S and P on N16 are the lead's to choose.

## Step 5 (asked by the lead 12-27 07:44: the comparison of the KV rule with PM-KVQ is this track's), frozen before PM-KVQ's N8 seed 2 and K's seed 2
Arm K (4 > 3 > 2 bit a block, oldest first, when full; L40S) against P (PM-KVQ as published, L40S) on N8, 200 items, two seeds, right by 12,288, the same cap. K has seed 1 on file (81.5 against 74.0), seen: so seed 2 alone is told beside the mean.
Reading, mean of two seeds an item, items resampled: BETTER if the lower end > 0; LEVEL if the interval lies inside +-3; else OPEN. H's draws on other cards are not used in the verdict. Differs between the arms: start 16 / 4 bit, unit layer / block, order, 3-bit step, 2-bit code: a comparison of two whole methods, no single factor gets the credit. Forecast +5.

## Step 4 READ (12-27)
C - H on N16, seed 1, 200 of 200 texts equal up to the first lowering: -0.5 [-5.0, 4.0] (62.0 / 62.5). OPEN by the letter (upper end over +3), so the plan asks for seed 2. NOT RUN, and why: the line goes on only at +5 or more over two seeds; with -0.5 here seed 2 would have to give +10.5 or more. The two exactly paired sets (N8 seed 2, N16 seed 1; 400 texts, post hoc) give +0.5 [-2.8, 3.8]. The KV rule line (which block, when) ends. NOT shown: that lowering costs nothing; a cost under about 4 points is not excluded.

## Step 4 CORRECTED (12-27 10:1x)
score169.py counted every maths text that ended after 16,384 tokens as wrong (found by the lead; N16 only). Re-scored at 24,576 (pu24_ files, read4c.txt; 19 to 22 maths texts an arm change, all upward): C 73.0, H 72.0, K 70.0. C - H +1.0 [-4.5, 6.5], still OPEN; before -0.5 [-5.0, 4.0]. The two exactly paired sets: +1.2 [-2.2, 4.8]; before +0.5 [-2.8, 3.8]. The decision stands: for +5 over two seeds, seed 2 would have to give +9. But N16 by itself no longer excludes +5.
Rule for later: every N16 grading uses E-0194/code/score24.py after the grader.
