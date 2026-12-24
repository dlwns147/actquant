# Research review 1224-0945

## Recommendation

**Continue the course chosen at 09:40 (measure the room first), but widen step 15 into a four-cell room table before anything is built.** Let C9/D9 finish, because they answer the user's ordered question. Then run the published forgetting in every cell of FP16 state / 7 MB state × KV 3 bit / KV 2 bit on the 634 benchmark items, per task. Step 15 as launched has only two arms, exact state and the 7 MB plan (`code/run194w.sh`), which is not enough to price the 99 MB goal.

The reason is that the 99 MB prize is itself mostly a stopping effect on MATH, and the file already says so:

- **KV half:** forced to close, the MATH gap KV3 − KV2 falls from 18.9 to 4.2 [0.8, 8.0] (`E-0193/step5.txt`).
- **State half:** FP16 − 7 MB goes from −13.6 to 0.0 [−3.0, 3.0] in the same file. Step 1d repeats it for plans: HX1017 − DB7 goes from +17.0 to +0.4 [−2.3, 3.0], with the answer in hand in 95–96 % of texts in every plan.
- **Consequence:** the last review counted MATH as 15 of the 34 items between static KV2 and KV3. A stopping control in every arm, which k1 now requires, may remove most of those 15. The static 99 MB cell would then rise toward the never-narrowed one, and the 5.7-point prize (84.2 → 89.9) could shrink to its ZebraLogic part.

So the two-arm step 15 can say "no room for state bits" while leaving the dynamic goal's own cell (KV2) unmeasured. The four-cell table answers both at once.

### The cheapest decisive test

1. **Room table.** Arms EE, RSR at KV3 (already launching) plus the same two at KV2, all with `dec194.py` forgetting, 634 items, paired per item and per task. Report right, wrong-finished and capped. Cost: the two KV2 arms add roughly the same GPU time as the two KV3 arms; I did not find that figure on file.
2. **ZebraLogic progress curve.** Forced close is empty there: 35 of 38 do not finish (decisions row 03:48). Take step 1d's method with an answer allowance long enough for a grid, at 4,096 / 8,192 / 14,336 tokens, for FP16 against 7 MB state and KV3 against KV2. This is the only place on file where compression may cost solving rather than stopping. The K/V numbers there (K 8.6, V 0.0) carry the conversion fault of step 6 and cannot be used.
3. **Freeze before output:** the spread across the four cells, per task, with forgetting on.

### What each outcome changes

- **Spread under 2 points pooled and on each task:** no allocation method, static or dynamic, can earn the acceptance at 99 MB / 16K. Tell the user. The contribution on file is then the finding itself: accuracy at a token cap ranks low-bit plans by who stops, and with explicit decay bits stop mattering down to some size. The next question becomes the minimum memory at equal accuracy, or a regime where the cap binds harder (the user's call).
- **Spread survives on ZebraLogic only:** price cuts on lost progress there, using the curve from item 2. Rerun the K/V order without the conversion fault on ZebraLogic first. MATH leaves the cost model.
- **Spread survives on both:** bits matter beyond stopping. Lift the hold on the joint arm, with forgetting in every arm and the rivals.

### Compared with the alternatives

- **Continuing as planned (two arms, then ZebraLogic forgetting):** right direction, but it decides only the state half. Adding the KV2 cells is cheaper than discovering later that the rival's 84.2 was a stopping number.
- **More head-level mechanism (which heads, what they hold):** steps 8 and 14 closed this honestly: no single head carries it, and the plan forbids further single-head tries. The published rule does at least as well (S77 61.2 against L22 57.8 closed, r45). C9/D9 is the last test worth buying here; after it, stop.
- **Strongest unmeasured alternative: the 7 MB record itself (RSR 89.6 against GGA+PW 25.4).** If the rival's deficit is also failure to stop, the published forgetting lifts it and the headline shrinks. Cheapest observation: the capped share of the saved GGA+PW run, on CPU. If most of its losses are capped texts, give it the same forgetting on the MATH subset. I did not open that run.

## Progress

**Last six hours (03:45 to 09:45).** The user ordered at 04:05 that "why is HX1017 best" be solved first. E-0194 answered most of it in about 180 runs:

- **The ranking is stopping.** On MATH, HX1017 86.4, FP16 72.7, DB7 69.3 collapse to ties when forced to close (step 1d, 06:15). DB7 also makes slower progress (+5.8 [2.7, 9.2] for HX1017 at 2,048–8,192).
- **Which heads forget decides, not how many.** Permuting the same losses among like heads loses the whole gain (41.0 against 58.2 closed, step 3). HX1017's own 22 heads suffice (+14.0 [10.0, 18.5], step 6a).
- **The brake is old thinking held at the moment.** On the same prefix after a stated answer, closing within 1,024 tokens goes from 11.9 to 28.4 (L22) and 35.8 (S77). Forgetting only before or only after keeps 0.93 / 1.00 of it for S77 (r144, r145), and step 12 gives STATE +13.4 against TEXT −5.2 (r156).
- **A calculation without accuracy orders the plans.** On 48 random texts it predicts HX1017 +1.8, HG7 +1.3, DB7 −0.4, W5S −1.1 against 47.2 / 45.8 / 33.8 / 30.8 closed (`step9e.txt`). It still overpredicts the permuted arms.
- **Not ours.** Shortening the slowest 77 heads is published (2612.29580) and matches or beats the 22.

**What the last chosen direction established.** Test (1) ran: the FP16 state's ZebraLogic gain is all in answers ended before 9,728 tokens (+4.8 [2.0, 7.5]), and it costs MATH −11.4 there (RESEARCH.md, review line). Test (2) ran and returned DELIVERY on the state half. The KV half missed its frozen line narrowly (4.2 against a third of 17.1 = 5.7 would pass on the 18.9 natural gap; the CI reaches 8.0). Test (3), the carried-state replay, never ran; E-0193 is on hold. Step 6 of E-0193 found that most of the bulk narrowing loss was the project's own double rounding (+11.6 of 14.9 recovered), so the order and K/V results await a rerun.

**Three days.** 12-22: Q9 halved forced KL and lost accuracy through cap hits. 12-23: read-shaped rounding set the 7 MB record, and write-law cures recovered W5S. 12-24: the goal changed to dynamic allocation, then the cause of the plan ranking was found to be stopping.

**Root cause of the stall.** Testing is fast, and the partner caught real faults before output (p1, p6, p7). The weak link is the endpoint, for the third day running: accuracy at a 16,384 cap mixes solving with stopping, and plans were ranked on the mixture. That is now measured rather than suspected. What is not yet drawn from it is that every number defining the goal's prize (84.2, 89.1, 89.9, 89.6 against 25.4) was scored the same way and has to be re-read under the control before it sizes anything.

## Material uncertainties

- **Double forgetting in step 15.** `dec194.py` applies the same 5 % decay to the 77 heads in exact and low-bit rows alike. The agreed min(1, d/r) compensation is not in it. The 7 MB arm therefore forgets more in total than the exact arm (its 421 two-bit heads plus the 77). A gap in that arm's disfavour could be over-forgetting and not bits; full compensation once collapsed HX1017 from 21.2 to 0.9 (E-0191 r153–156). "Under 2 points" is safe to read; a larger gap is not, without the achieved retention per head reported for both arms.
- **Forgetting has a cost.** S77 raises wrong finished texts and loses −0.150 [−0.281, −0.025] nat on the answer at 8,192 (r46). ZebraLogic is untested.
- **Development prompts.** The mechanism rests on 160 non-benchmark maths prompts, and 9c/9 on 32 texts selected for high hazard. The benchmark evidence is steps 1d and 5 only.
- **What I did not verify.** The KV width of the step 15 specs (the spec folder is not under the records root), the per-arm cost of step 15, and the GGA+PW run. I ran nothing.
- **Sources.** I opened the abstract page of [2612.29580](https://arxiv.org/abs/2612.29580): it attributes the failure to round-to-nearest stalling decay in the slowest heads, and mentions no forced-close baseline. I also opened [2501.19393](https://arxiv.org/abs/2501.19393) (budget forcing). Other ids above are cited from the project's own k1 record, not opened by me.

```review
direction: {next: "After C9/D9, widen step 15 into a four-cell room table: published forgetting (dec194) in FP16-state and 7 MB-state arms at KV3 and KV2 on the 634 benchmark items, per task, plus a ZebraLogic answer-in-hand curve at 4,096 / 8,192 / 14,336 tokens; build no allocator and run no further head-level test before it is read", why: "The 99 MB prize is mostly stopping on MATH in both halves, so the static rival and the state gap must be re-measured under the stopping control that k1 now puts in every arm; the launched two-arm step 15 leaves the goal's own KV2 cell unmeasured", evidence: "E-0193/step5.txt: MATH KV3-KV2 18.9 natural -> 4.2 [0.8, 8.0] forced, FP16-7MB -13.6 -> 0.0 [-3.0, 3.0]; E-0194 step 1d: HX1017-DB7 +17.0 -> +0.4 [-2.3, 3.0], answer in hand 95-96 % in every plan; r45 S77 61.2 vs L22 57.8 vs exact 43.8 closed; r144/r145 shares 0.93/1.00; r156 STATE +13.4, TEXT -5.2; E-0193/step1.txt 84.2 / 89.1 / 89.9; process/prior/k1/decision.md; code/run194w.sh (EE, RSR only)", test: "Right answers per item with forgetting on, across FP16/KV3, 7MB/KV3, FP16/KV2, 7MB/KV2, per task, spread frozen before output; ZebraLogic progress curve FP16 vs 7 MB and KV3 vs KV2", cost: "Two KV2 arms beyond the two already launching (about the same GPU time again; not on file) plus the ZebraLogic curve, comparable to step 1d's 2.4 GPU-h", decide: "if the four-cell spread is under 2 points pooled and per task then tell the user there is no room for bit allocation at 99 MB / 16K and re-pose the goal as minimum memory at equal accuracy or a harder regime; otherwise if it survives only on ZebraLogic price cuts on lost progress there and rerun K/V order without the conversion fault; otherwise lift the hold on the joint arm with forgetting in every arm and rival"}
blockers: []
```
