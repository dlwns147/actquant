**What the user wants.** The user wants a score, search or fix that is measured to be better than X and whose cause is understood (12-29 17:00). It must hold generally, not only on these tasks (12-29 15:1x). The newest ask is how to solve the storage loss, and why everything is judged at 4K only (12-30 13:58).

Ruled out:
- added forgetting, or any score built on texts ending;
- token positions and pruning;
- grouping heads, or a second model before the root cause is found;
- deciding alone.

**What the results establish:**
- The order of cuts is at a flat optimum. 80 queues come within 1 % of X, yet shuffling heads costs 20–37 points.
- Fill (rounding once in 9 writes) cuts KL to .38–.60 of X's at the last plans. It also makes the price right.
- Fill does not move right lines (−1.0 / −1.1).

**What the facts leave out:**
1. Fill's KL gain sits almost all at the **last** plan. At earlier plans the total KL ratio is .82–.87 (r3857, r3861), and most lines are written under those earlier plans.
2. The ceiling is in the slip counts. The uncompressed model makes 2.80 recall slips per 100 lines (r3567), X 6.40, fill 4.49. Yet nothing-lowered reaches only 72.1 % right lines. So most wrong lines are not memory slips: they are the model's own errors, plus lines past the wall (X stops at line 371 of 420).
3. X at .50 ≈ 72.1 % × 371/420 = 63.7, against 63.3 measured. X is already at the model's own rate times its reach.

**(a) Cause.** Three readings compete:
- **Dilution / ceiling.** State error is a small share of the wrong lines. Fill removes 1.9 slips per 100 lines, which is below the ±2-point noise of 100 texts. This predicts fewer slips with flat right lines, which is what was seen.
- **Timing.** The KL gain falls where few lines remain before the wall. This predicts that fill's slip reduction clusters in the last third of the lines.
- **KL is the wrong quantity** (direction of the effect, feedback through the model's own words). This predicts no fall in slips, and slips did fall, so it is the weakest.

Dilution plus timing is best supported. The frozen bar could not have been met even by a perfect state: nothing-cut is only +2.6 [1.3, 4.1] at .50 and +0.4 at .60.

**(b) What is worth doing.** Not another order, price or write variant at 4K. Inside the user's menu (state floor 2 bit with PW, KV floor 2 bit, no eviction), the remaining loss is the **wall**: texts still running when everything is lowest. Only two things move it: the bytes of the lowest setting, or shorter correct texts.

Fill can act on the second without forgetting:
- Weak writes lengthen the output (E-0187: +1,422 tokens; E-0191: weak writes are the cause).
- Fill halves the state damage at N8 and N16, where X's KL is 44.6 and 92.2 against 37.7 at 4K.
- That is damage repair (moving back toward the original model's length), not added forgetting. It acts where X runs into the wall: MATH and ZebraLogic at .50, 8K and 16K.

**The one test to run first: zero GPU, from texts already on file.**
- **Step 1.** On the r3890 outputs (X against fill, .50 and .60, same 100 texts), split each line's verdict into: fresh slip, carried error, format break, and not reached; then bin by third of the text.
  - Kills "fill helps answers here" if the right lines that fill's fewer slips should save number under 1 per 100 lines.
  - Forecast: about +1, from the 1.9-slip fall times its share of wrong lines (~0.5). This is unknown until counted.
- **Step 2, which decides whether any GPU run follows.** From the existing X and nothing-lowered texts on MATH and ZebraLogic at N8/N16 .50, take the token excess of X over nothing-lowered on the same items, and the share of X's texts cut at the wall.
  - If X's texts are no longer than uncut, fill cannot gain by shortening: stop.
  - If the excess is at least 500 tokens: run X against X+fill there, with prices retaken under fill (step 300a showed they forecast within 10 %). Use 200 items × 2 seeds; killed if ended share rises by less than 3 points.

**(c) Ceiling.** Yes: on the counters task at N4 .50/.60, X is at its ceiling. Room within reach is +2.6 to +4.4 at .50 and +0.4 to +2.1 at .60, against a ±2 CI. A difference between write rules or scores can show only where three things hold:
1. X's excess error over nothing-lowered, within reach, is at least twice the CI half-width.
2. The extra state damage falls on lines that are still to be written.
3. Reach does not bind.

You know before running by computing room within reach and X's slip excess by position from runs on file. Longer targets (8K/16K), where state KL is 2.4× larger, are the first candidates; this also answers "why only 4K".

**What not to do now:**
- More cut-order searches, learned whole-plan predictors, or re-taken prices. The loop ended at step 294, and step 301 failed.
- Key-row cuts. The user calls them pruning.
- The 9B model (stopped by the user).
- Widening the queue or queue-length menus. V lost at 8K and 16K.
- Accuracy runs at 4K counters with 100 texts. They cannot resolve the available room.

**Earlier decisions that were wrong:**
- Step 300's frozen accuracy bar was set without first checking the room within reach (+2.6), so it could not pass whatever fill did.
- Fill was graded with X's old prices, though step 300a showed the prices change under fill.
- Using KL at a held last plan as the gate to answers mismeasures where answers are made.

Going on with fill as the deployed write rule is right: same bytes, state write time .36 of before, and the price made right.

**Nearest work.** PACE (2610.29545) and LeapQuant (2609.38166) already round less often at fixed widths. Neither prices the frequency change into a queue that lowers widths during generation, and neither looks at its effect on how long the output runs. I did not open them on the live web, and `near.md` holds neither, so this comparison rests on the records' description.

**Question for the user:** since inside this menu the wall can move only through shorter correct texts or cheaper lowest settings, may the lowest settings themselves (state below 2 bit, or the FP8 queue's width) be reopened?

Requirements:
- 2026-12-29 17:00 "기여점을 찾는게 목표가 아니라 더 나은 점수, 방법, 해결책을…": every step above is judged against X on measured right answers, not on what can be claimed.
- 2026-12-29 15:1x "망각을 잘해서 정확도를 올리는건…": no forgetting. Shorter texts may come only from repairing write damage, checked against the uncut model's length.
- 2026-12-30 13:58 "왜 4k로만 판단하고… 저장 손실에 대한 근본적인 해결책이 뭔데?": fill is kept as the fix for the storage loss, and the next test moves to 8K/16K.
- 2026-12-30 13:44 "왜 9b로 갑자기 넘어가는 거지": no 9B work.
- 2026-12-29 23:41 "토큰 단위는 지금 고려할게 아니라니까": units stay one state head and one KV head's K or V.
- 2026-12-30 05:43 "그냥 pruning으로 느껴지는데": key-row cuts are dropped.
- 2026-12-28 07:49 "더 낮출수 없으면 끝내야 하지않나": the wall is kept as the end, and the only levers named are reach and length.
- 2026-12-28 21:48 "토큰 로짓 등 모든 걸 고려해서": the first test splits line verdicts by error type and position rather than reading the right rate alone.
- 2026-12-30 13:47 "중요한 판단을 너혼자 하나": this is one blind answer for the joint decision. The menu question goes to the user.
