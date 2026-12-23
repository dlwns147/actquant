# E-0193: shrinking KV and state during generation at a fixed memory cap
Goal set by the user 2026-12-24 (CHARTER D1). Consults 1224-0220, 1224-0230 (Codex blind, then on the bound).

## What is known without a run (process/consults/1224-0230/bound.txt)
Text = 634 items (88 MATH, 546 ZebraLogic), one seed. S7 = HX1017 widths + quad + RSR, 7 MB state. Bytes = state + 8.4 MB ring + cached tokens x KV bytes per token (6,656 at 3 bit, 4,608 at 2 bit).
A text that ends before the switch is the same as under the first plan, so its score is known. Longest text 1,543 + 16,384 = 17,927 cached tokens.
- 128 MB: static S7/KV3 89.6, a harmless FP16 -> S7 switch would give 90.2. No room pooled (ZebraLogic +3.5, MATH -17): not tested first.
- 99 MB: only S7/KV2 fits every text (84.2; 98.0 MB). S7/KV3 fits until 12,560 cached tokens: 536 right already secured against 534 for static; 88 texts still open; switch harmless -> 568 (89.6). Room: up to about 5.4 points.
- At 99 MB a static per-layer mix has no slack (4,663 B per token allowed, KV2 needs 4,608), so static S7/KV2 is the best static plan of this menu.

## Step 1: is the room real, and does the order of narrowing matter? (frozen before any output)
Rows: every S7/KV3 text still open at 12,544 cached tokens: 88 of the 634 + 33 more from two extra MATH seeds = 121 rows (code/mk193.py). Run again from the start with the same seeds; tokens before the first switch must equal the old ones (check, reported).
Stored values are really requantized 3 -> 2 bit (code/brk193.py). State fixed at S7. Arms, all within 99 MB at every length:
- BULK: all 8 attention layers at 12,544.
- FWD: one layer each time memory is full (12544, 13056, 13568, 14080, 14720, 15488, 16256, 17152), first attention layer first.
- BWD: the same times, last attention layer first. FWD and BWD are the two ends of a depth order, not candidates: they measure how much order is worth.
References on record: S7/KV3 without a switch (over the cap at the end), static S7/KV2.
Readings (634 items paired, bootstrap 10,000, rng 0; accuracy = right among all, cap = wrong):
1. BULK - static S7/KV2: WIN if >= +3.0 points with CI > 0; NO GAIN if the CI's upper end < +3.0; else OPEN.
2. Order, on the 121 rows clustered by item: ORDER MATTERS if FWD - BWD has a CI off 0; SPREADING HELPS if the mean of FWD and BWD minus BULK has CI > 0. Not off 0 = not shown at this size (about +-10 points), not equal.
3. BULK - no switch, on the 121 rows: the price of the switch. Also tokens after the switch, closing, capped texts, broken answers, read from the texts.
Forecast: BULK 18 of the 88 right (87.4 %, +3.2), no switch 32; FWD and BWD 20-24; order not shown.
What follows: WIN -> step 2, the joint arm: FP16 state / KV3 until 9,833 tokens, S7 / KV3 until 12,544, then KV narrowing, against the best KV-only arm; and the cost that picks the order. NO GAIN -> requantized old values or 2-bit new values? split those two before anything else.
Not claimed: progressive KV narrowing is published (PM-KVQ, 2505.18610); step 1 builds our rival and measures the room. Limits: plan HX1017 was picked with MATH / Zebra accuracy; one model; conversion scratch of one layer is not in the byte count (streamed tiles in a deployment; to be measured).
Budget: 3 arms x about 0.4 GPU-h + smoke.

## Amendment to step 1 (2026-12-24 02:36, after the smoke, before any step 1 output)
- Smoke r1: 32 of 32 layer switches done. But all 4 texts left the recorded tokens about 100-125 tokens after the prompt, long before the first switch (other batch size and GPU type; cause not tested). So "same as the old run until the switch" does not hold for a rerun.
- Now the recorded tokens are FORCED up to 12,544 cached tokens (specs/fork.json, sampler stream kept), then the text runs free. The score of texts that ended earlier stays the recorded one.
- New arm NOSW: same forced tokens, KV stays at 3 bit (over the cap at the end; the reference of reading 3 and the ceiling), replacing the old run's own continuation.
- Reading 1 uses recorded scores for the 546 ended items + this step's 88; static S7/KV2 as recorded.
- Bytes (partner p1): FWD / BWD fit 99 MB only with one KV pool shared by the layers and streamed conversion; not built. They are quality readings until that is measured. BULK needs 100.3 MB in the present padded layout, 98.0-99.0 right-sized, conversion scratch extra.

## Step 2: does shrinking the state as well add anything? (frozen 2026-12-24 02:50, before any step 1 or step 2 output)
Joint path within 99 MB of live bytes: FP16 state + KV 3 bit until 9,728 cached tokens (25.2 + 8.4 + 64.7 = 98.3 MB) -> state into the 7 MB codec, KV 3 bit until 12,544 -> KV 2 bit, all layers (JOINT). Runs whatever step 1 says (partner p1).
Rows: every finished FP16 / KV3 text still open at 9,728 (131 of the 634 + 71 from two extra MATH seeds = 202; code/mk193j.py), recorded tokens forced to there. Texts that ended before keep their recorded score. Known small difference: prompts are read with the codec's prefill here, unquantized in the recorded runs.
Reading: JOINT - BULK, 634 items paired, bootstrap as step 1; also per task. STATE ADDS if CI > 0; NO GAIN if the CI's upper end < +2.0 points; else OPEN. If a staggered arm beats BULK in step 1 it becomes the rival of a second joint arm, not of this one.
Forecast: ZebraLogic +2.5, MATH -12, pooled about +0.5 = no win for a uniform FP16 start. If so, the state question is WHICH heads to keep precise early and which to let forget (E-0192 step 5b), not whether to start precise.

## Step 2, amended 2026-12-24 02:59 (step 1 read, no step 2 output yet)
- Conversion check first (r11): the converted state's relative error (mean over rows of the layer median, and the worst layer) must be within 1.25 x of the native codec's at the prompt end; else no joint run is read.
- Two joint arms: JOINT-BULK against BULK (as frozen) and JOINT-FWD (KV narrowed one layer at a time from the first) against FWD, the best KV-only arm. The claim-bearing comparison is JOINT-FWD - FWD, same rule: STATE ADDS if CI > 0; NO GAIN if the upper end < +2.0; else OPEN.

## Step 3: by what path does narrowed KV keep a text from ending? (frozen 2026-12-24 03:06, before any step 3 output; consult 1224-0305; user: root cause, no loose plan comparisons; step 2 HELD)
Seen after step 1 (post hoc, path193.txt, redo193.txt): narrowed arms write old text again more (8-token pieces, first 1,024 free tokens: BULK +3.2 points [1.9, 4.6], BWD +3.2, FWD +0.3; same order as the loss) and offer a close less often later. The state arms of E-0192 show the same sign (DB7 +4.3 in tokens 1K-4K, cured of its two-bit heads' error +0.4). Across texts it does not separate those that end from those that do not (24.0 / 23.2): a symptom so far, not a cause.
Fixed: 7 MB state, switch of all layers at 12,544, the same 121 texts and seeds. Only the kind of error changes.
3a. Is the answer lost or only not delivered? </think> is forced at 14,336 cached tokens into the arm's own text (63 texts open in both), then up to 1,500 tokens. Accuracy NOSW-forced against BULK-forced, paired. LOST PROGRESS if NOSW - BULK >= 8 points with CI > 0; NOT DELIVERED if |difference| < 8 and BULK-forced exceeds the same texts' natural BULK accuracy by >= 15 with CI > 0; else OPEN.
3b. Wrong place or wrong content? K only narrowed (attention scores misplaced, contents good) / V only narrowed (right places, contents blurred), against BULK and NOSW: right, cap, redo in 1,024 tokens. ROUTING if K only takes >= 2/3 of BULK's loss of right answers and V only <= 1/3; CONTENT the reverse; else BOTH.
Forecast: 3a NOT DELIVERED (difference about 3). 3b ROUTING: a query lands on old steps, which are then written again.
What follows: ROUTING -> the cost of narrowing a layer is how far its attention moves among old steps (score error over the gap between its top keys), readable without accuracy; CONTENT -> error of the value read. Then the same split for the state: is what is read misplaced or blurred?

## Correction to 3a (2026-12-24 03:26, after r14 / r15 were read)
My selection was wrong: the 63 texts are those that NEVER end in either arm (I filtered on the whole text, not on the first 14,336 tokens). Their natural score is 0 by construction, and the texts that carry the damage (ended without narrowing, not ended with it) are missing. No verdict from r14 / r15 alone. Added: all other texts open at 14,336 in each arm (specs fdNOSW, fdBULK). The reading then uses, among texts BULK leaves unfinished but NOSW ends right: the share right when BULK is forced to close. NOT DELIVERED if >= 2/3, LOST if <= 1/3, else BOTH; per task beside it.

## Step 4: which layers does narrowing hurt, and by what? (frozen 2026-12-24 03:33, before any output)
On identical tokens (recorded texts, 1,040 tokens after 12,544; 7 MB state, KV 3 bit), with the model's own queries: per attention layer, how far 2-bit K moves the attention over old tokens (total variation) and changes what is read, how much 2-bit V changes what is read, relative to the size of the read. No accuracy, no closing used.
Must hold first: the read rebuilt here equals the kernel's (median relative difference < 2 %).
Test against step 1 (on record): FWD keeps the late layers wide longest and wins; so the late four layers must show a larger relative read error than the early four (both together) in > 2/3 of the texts. If not, a layer's own read error does not explain the order, and what the rest of the network does with the error is what counts.
Limit: eight layers and one known ordering cannot validate a cost; if this passes, a held-out test follows (narrow one layer only, predicted order written first).
Forecast: passes; K dominates in the late layers.

## Amendment after partner p3 (2026-12-24 03:35, before any fd* score, extension or step 4 output)
- 3a censoring. Nearly every ZebraLogic answer cut at 1,500 tokens was still working on the puzzle in the answer (74 of 74 but one). Every cut answer (fc*, fd*, both arms) is continued from its own text to the original limit of 16,384 generated tokens (specs fxNOSW, fxBULK; code/mk193x.py). Verdict only on the continued rows, per task; rows cut even then are counted apart as "not finished", never as "solution absent".
- Control: the texts still thinking at 14,336 in BOTH arms that end right without narrowing: the same texts, same forced close, NOSW next to BULK. The frozen shares (2/3, 1/3) apply only if NOSW-forced itself delivers >= 2/3 on them; if it does not, forcing the close is what costs the answer and 3a says nothing about narrowing.
- Because work inside the answer continues the thinking, a right forced answer on ZebraLogic shows "can still be solved in the tokens left", not "was already solved".
- Step 4, second reading beside the frozen test: exposure. FWD and BWD differ only in how long each layer stays at 2 bit: mirrored pairs (1st/8th 4,608 tokens, 2nd/7th 3,200, 3rd/6th 1,920, 4th/5th 640). Per text: S = sum over pairs of weight x (late minus early relative read error, K+V). S > 0 predicts FWD better. Reading: share of texts with S > 0, and S on texts only FWD gets right against texts only BWD gets right, per task (AUC, text-group bootstrap). A layer's read error EXPLAINS the order only if S > 0 in > 2/3 of the texts AND the AUC's CI is above 0.5; first part alone = consistent on average, not explained.
- Scope: the read is measured before the output gate and everything after it.

## Step 4b: why does 2-bit K push attention out of the recent window? (written 2026-12-24 03:45, after the 3-text smoke, before the 121-text output)
Seen in the smoke (r20, 3 texts, positions 512+; post hoc): the share of attention on the recent unquantized window falls by 0.12-0.16 in every one of the eight layers when old K goes from 3 to 2 bit. One-sided, not scatter.
Two candidate causes, told apart by columns added in att193b: (i) convexity: zero-mean score noise eps on old keys raises sum exp(s + eps) by about var/2, so old tokens as a whole gain; then half_var is about lse_old and mean_eps about 0. (ii) a systematic score shift or gain from the 2-bit grid: mean_eps about lse_old, gain away from 1.
Prediction: the push is present at 12,544+ (window share falls by > 0.05 in >= 6 of 8 layers); (i) carries more than half of it. Restoring the window share by one number per head and step (err_K_fix) removes more than half of the squared read error from K, else misplacement AMONG old tokens is the larger part.
What follows: if the push is the larger part -> causal test at FIXED allocation (same 121 texts, BULK): subtract the predictable push from old scores and see whether the lost answers come back. If not -> where among old tokens attention goes.

## Step 5: is the MATH gap between static cells an answer held but not delivered? (review 1224-0345 D2; frozen 2026-12-24 03:50, before any step 5 output; step 3a's extended score was read: MATH lost texts 6 of 7 right when forced to close, ZebraLogic 5 of 8)
Fixed: recorded texts of three static cells, 88 MATH items x 3 seeds: 7 MB state / KV3, 7 MB / KV2, FP16 state / KV3. Those still thinking at 14,336 cached tokens get </think> there and go on to 16,384. Texts that ended or were already answering keep their recorded score.
Reading (natural and forced accuracy, paired, bootstrap by item): KV DELIVERY if the forced KV3 - KV2 gap is <= 1/3 of the natural one; STATE DELIVERY if forced FP16 - 7 MB rises above -6 points. A forced close is a diagnosis; it is a published control (budget forcing, 2501.19393) and enters the score only on the user's word.
ZebraLogic not run: 35 of 38 answers forced to close do not finish at the limit, the reading would be empty.
Then (D1): the FP16 gain on ZebraLogic, does it come before the switch, through the text, or through the carried state. From bound.txt: at 9,375 cached tokens FP16 has 81.7 right against the 7 MB state's 78.0 at 9,705, i.e. the whole +3.5 is already there; MATH 55.7 against 67.0, 11 of the 17 points.
Forecast: KV DELIVERY yes, STATE DELIVERY yes (forced FP16 - 7 MB about -4).

## Step 4 / 4b READ (r22, 120 texts with samples, positions 12,608-13,504; step4.txt, step4b.txt)
- Frozen step 4 test FAILS: the late four layers have the larger relative read error in 42 % of the texts (needed > 67 %), exposure S > 0 in 6 %, AUC 0.15. A layer's own read error does not explain why narrowing from the first layer wins. My forecast was wrong; no per-layer cost is built on it.
- Step 4b: the push out of the recent window is there in 8 of 8 layers (share falls 0.10-0.13). My prediction (convexity) is WRONG: half_var is 0.19-0.26 of a push of 0.8-1.1 nats; the rest is mean_eps (0.6-0.9), and the slope of new on old scores is 1.11-1.13. The 2-bit values are blown up, not only noisy. Restoring the window share removes 57 % of the squared K read error.
- Why (arithmetic, checked on random numbers): 3-bit codes 0..7 put on a 2-bit grid of the same range: step 7/3 is not whole, so the two middle codes 3, 4 (0.5 steps from the middle) go to 2.33, 4.67 (1.17 steps). Rounding twice gives slope 1.14-1.16; straight from the original values 1.01-1.03; 4 -> 2 bit (15/3 whole) 1.01-1.03. So it is a fault of OUR 3 -> 2 conversion, in every narrowed arm of steps 1 and 3 and not in static KV2. PM-KVQ halves widths (16, 8, 4, 2), so it has no such push; Downshift cuts 8 -> 4 and reads the middle of the cell.

## Step 6: does this conversion push cause the lost answers? (frozen 2026-12-24 04:00, before any output)
Fixed: allocation, bytes, switch point, 121 texts, seeds. Only how STORED 3-bit values become 2 bit (brk193s.py), all layers at 12,544:
- GAIN: the same 2-bit codes as BULK, stored scale divided by the group's own slope (push removed, every rounding choice kept). The causal arm.
- PAIR: codes merged in pairs, read at the middle (no push, and smaller error: 0.19 against 0.28 of the variance on random numbers).
- PAIR-FWD: PAIR with the one-layer-at-a-time schedule from the first layer: what it does to the best KV-only rival.
Must hold: the arena check PASSES (stored values = intended, < 2 %).
Reading, right answers on the 121 texts, bootstrap by group: the push is A CAUSE if GAIN - BULK has CI > 0; it is THE MAIN cause if GAIN recovers >= 2/3 of the 14.9 points NOSW - BULK. NOT the cause if GAIN - BULK < +4 with the CI's upper end < +9. PAIR - GAIN: the part of the scatter. PAIR-FWD - FWD: no claim unless CI > 0.
Forecast: GAIN +7, PAIR +9, PAIR-FWD +2.
What follows: if it is a cause, steps 1 and 3 are re-read as "narrowing + a conversion fault", the KV-only rival is raised to PAIR-FWD, and the same question (does converting add a systematic gain?) goes to the state switch. If not, the push is harmless and the scatter among old tokens is next.
