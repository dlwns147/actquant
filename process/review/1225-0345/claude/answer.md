# Research review 1225-0345

## Recommendation

**Tell the user the cause question has reached their own criterion, stop localising the stop, and make the next measurement the accuracy-versus-peak-memory frontier with the deadline as a variable.** Start with the part that needs only stored records.

Three reasons this is the right move now:

1. **The user's criterion is met, with one limit to state.** The criterion (12-24 04:04, `process/goal_sources.md:175`) is that a cause counts when a rule built from it, without accuracy, gives as good a plan.
   - Step 62 met its frozen rule on 746 never-used items: switch 74.9 against HX1017 74.4, +0.54 [-1.34, 2.41] (r853, 01:49).
   - The limit: with the same compensation the hand-found widths (HC) are still ahead, by 1.26 [0.16, 2.37] on the 634 items and by 1.74 [-0.40, 3.89] on the never-used ones.
   - Whether that closes the question, and whether the hold on E-0193 is lifted, is the user's call. They have not been told yet.

2. **What the plans still differ by at 7 MB is mostly ending, and a published stop removes it.**
   - Maths, 88 items, two seeds, one stop at 14,336: static A2 96.6, switch 98.3, HC 98.3 (step 64, r813).
   - Never-used maths: the stop lifts every plan by 37 to 42.5 points and no pair differs (step 64m, r848).
   - The FP16 state and KV 2-bit showed the same on 12-24: the state gap goes from -13.6 to 0.0, and the KV3 - KV2 gap from 18.9 to 4.2 (E-0193 r24, 04:06).
   - Puzzles are different. A stop gives at most a point (steps 64z, 64y), and what survives is answer-phase retention: finished-wrong answers fall from 16.2 % to 0.3 % (step 61, r765).

3. **The current line is now chasing about eight items.** Step 66 and partner p24's follow-up aim at the 1.26 points between the switch and HC.
   - That gap sits entirely in 5 to 6 house puzzles: -4.7 [-8.7, -0.8] on 264 items (size67, 03:07).
   - Step 66's endpoint is closing by 4,096 tokens. p24 showed 60 of HC's 68 extra early closures fall where HC has no accuracy advantage.
   - So step 66 can explain shorter texts but not the accuracy gap. Read it, record it, and do not open the band hunt on large puzzles.

## The idea the records already contain

Tokens are the memory, and the state is not.

- The state is 7 MB of a budget near 99 MB; the KV pool is the rest and grows with every token (E-0193 `log.md:10`, as logged; I did not verify the bytes).
- Step 1d (r17, 12-24 06:15) gives HX1017 on maths forced to answer at T tokens: 79.2 at 2,048, 92.0 at 4,096, 93.9 at 8,192, 95.5 at 14,336. Natural at 16,384 is 86.4.
- So a stop at 4,096 beats the natural run while holding a quarter of the KV.
- Step 65 (r856) gives puzzles with the table opened at 4,096: HC 88.5 and switch 85.9 in hand, against about 93 natural.

The goal is to narrow the state and KV as tokens grow at fixed memory. Its strongest rival is therefore not a static plan or PM-KVQ. It is "stop earlier and keep the KV wide", and nobody has put it on the same axis.

Prior k15 took the deadline as a common condition (23:48). That is right but does not go far enough: the deadline should be a knob that trades against bits, not a fixed 14,336.

Outside work points the same way:

- [Not All Bits Are Equal](https://arxiv.org/html/2510.10964v1) charges memory as weights plus KV at the forced budget, on Qwen3. It finds KV eviction and quantisation move the frontier most under 10 GB, and that 2-bit KV still loses much. It has no recurrent state and no narrowing over time.
- [Quantized Reasoning Models Think They Need to Think Longer, but They Do Not](https://arxiv.org/abs/2606.00206) reports that up to 52 % of quantised failures held the right answer mid-way. Its fix is a logit penalty on "wait / but / alternatively", which cuts length by 12 to 23 %. This is a second published stop remedy; I read only the abstract summary.

Neither covers the niche that stays open here: items that need the tokens (5 to 6 house puzzles), where narrowing is the price of continuing to think.

## The cheapest decisive test

**Stage 1, records only (no GPU, does not touch the hold).** Build one table of accuracy against computed peak bytes for cells (plan, KV bits, stop T).
- Sources: step 1d, steps 64, 64m, 64y, 65, the E-0108 grid, and E-0193 r13, r24, r27.
- Split it by maths, small puzzles and 5 to 6 house puzzles.
- Mark which cells are missing.

**Stage 2, after the user lifts the hold (about 6 to 8 GPU-h).** Fill the missing cells.
- Arms: HC state with KV 3 bit, KV 4 bit and bf16, generated to 4,096 and 8,192 tokens and then forced to answer, on the 634 items.
- Each arm costs a quarter to a half of a 2.8 GPU-h full run.
- Compare with the best narrowing arm on file at equal peak (GAIN, r27).

**What each outcome changes.**
- If "stop earlier, KV wide" matches or beats narrowing at equal peak on every task, the goal as worded is dominated by a published deadline. The user should hear that before more is built.
- If narrowing wins only on the large puzzles, that is the method's place. The decision to study becomes per text: stop, or narrow and go on. The table-opened probe from steps 64y and 65 is the signal for it, and answer-phase retention is the state cost to carry.

## Against the alternatives

**Continuing (step 66, then the large-puzzle band).** It is honest work and nearly finished, but its prize is 1.3 points at a budget where HC already exists. Its model is a mean law without noise, read on speed. It serves the "why" question only on the part of it that the user's stated criterion does not require.

**The strongest unmeasured alternative.** The owed rivals under the same stop: GGA+PW and DAMP with a deadline at equal bytes (k15).
- The cheapest observation is to force the texts still thinking in the stored E-0189 GGA+PW generation, about 0.4 GPU-h, as step 64 did.
- I expect maths to level out and puzzles to keep their gap through broken answers. That is a guess from DB7 (95.1 forced on maths) and from F1's 16.2 % finished-wrong.
- It is worth buying, because it fixes what the state contribution is: if puzzles level too, state placement at 7 MB is not a lever at all.

## Progress

**Six hours (21:45 to 03:41).** About 100 runs. Both reviewers' missing arm ran and decided.
- Static A2 against the switch, two seeds: 90.55 against 92.35, +1.8 [0.55, 3.15], all of it maths (+13.1) and none on puzzles (r800).
- Step 64 then showed the maths difference is ending, not solving: 34 of A2's 38 endless texts held the answer.
- The carried-state switch holds: 92.4 against replay 91.5 (r765).
- The frozen candidate went once to never-used items and met its rule (r853).
- Step 65 refuted the researcher's and Codex's shared guess: the cause-built thinking map stops later, it does not solve later (r856).
- Scoring stayed closed until candidates were fixed. Partners p20 to p24 each corrected a sentence that said more than was measured, and the corrections were taken.

**Three days.** 12-22: local fidelity does not predict long generation. 12-23: the write law matters more than widths. 12-24: forgetting helps ending and harms answering, and a plan built from that equals HX1017 as deployed. The chain from HX1017's score to mechanism is closed as far as the benchmark can resolve it.

**What the last direction left open.**
- The switch below HC (cut texts on large puzzles).
- A one-store switch with measured peak (B1); it is still owed if the switch is kept.
- Whether late puzzle texts are unsolved or solved and lost (64x gave no reading).
- One seed on never-used items.
- The rivals under the deadline.

**Root cause of the stall.** Not ideas and not speed. The benchmark at 7 MB with compensation is saturated, so the effects being chased are 1 to 2 points with intervals as wide. The endpoint is also natural accuracy at one cap, which mostly measures ending. The large effects on file are elsewhere: KV 2 against 3 bit lost 14.9 points, the conversion gain returned 11.6 of them, and the stop is worth 37 to 42 points. The budget went from 280 to 330 GPU-h on the small ones.

## Uncertainties

- Numbers are as logged in `experiments/E-0194/log.md`, `plan.md`, `partner/p24.md` and `experiments/E-0193/log.md`. I opened no raw step files and ran nothing.
- Step 1d is 88 maths items at KV 3 bit. The curve against T for puzzles exists only at 4,096 and 14,336.
- The peak-byte figures for KV are the researcher's, and E-0193's are live bytes, not measured peak.
- `RESEARCH.md` is dated 12-24 02:31 and carries none of this.
- "Met the criterion" is my reading of the user's sentence; equality with HC is not shown.

Sources:
- [Not All Bits Are Equal (arXiv 2510.10964)](https://arxiv.org/html/2510.10964v1)
- [Quantized Reasoning Models Think They Need to Think Longer, but They Do Not (arXiv 2606.00206)](https://arxiv.org/abs/2606.00206)

```review
direction: {next: "Read step 66 and stop there (no band hunt on large puzzles); report to the user that the cause-built plan equals HX1017 on never-used items, with the HC limit, and ask about the E-0193 hold; meanwhile build from stored records the accuracy vs peak-memory table over (plan, KV bits, stop T), then fill its missing cells", why: "At 7 MB the plans differ mostly by ending, which a published stop removes; KV grows with tokens and is most of the memory, so 'stop earlier, KV wide' is the unmeasured strongest rival of narrowing over time, and the remaining state line chases about 8 items", evidence: "E-0194 log.md: r853 SW 74.9 vs HX1017 74.4 (+0.54 [-1.34, 2.41]), vs HC -1.74 [-3.89, 0.40]; r800 SW - A2 +1.8 [0.55, 3.15], SW - HC -1.26 [-2.37, -0.16]; r813 forced maths 96.6 / 98.3 / 98.3; r848 stop +37 to +42.5, no pair differs; r17 step 1d HX1017 forced at 4,096 = 92.0 vs natural 86.4; r856 puzzles in hand at 4,096 HC 88.5 / SW 85.9; size67 gap all in 5-6 houses -4.7 [-8.7, -0.8]; p24 60 of 68 early closures without accuracy gain; E-0193 r24 KV3 - KV2 18.9 -> 4.2 forced, r27 GAIN +11.6 of 14.9; arXiv 2510.10964, 2606.00206", test: "Stage 1 (records): accuracy vs computed peak bytes for cells (plan, KV bits, T) by maths / small puzzles / 5-6 house puzzles. Stage 2 (after the hold is lifted): HC state with KV 3 bit, 4 bit, bf16 generated to 4,096 and 8,192 then forced to answer on the 634 items, against the best narrowing arm at equal peak; beside it GGA+PW with the same stop from the stored E-0189 texts", cost: "Stage 1 no GPU; stage 2 about 6-8 GPU-h; GGA+PW forced about 0.4 GPU-h", decide: "if stop-earlier with wide KV matches or beats narrowing at equal peak on every task then tell the user the goal as worded is dominated by a deadline and reset it before building; otherwise narrowing has its place on the texts that need the tokens (large puzzles), and the method to build is the per-text choice of stop or narrow-and-continue with answer-phase retention as the state cost"}
blockers: []
```
