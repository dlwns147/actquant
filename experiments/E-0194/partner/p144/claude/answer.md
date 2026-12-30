**Recommendation: don't make Qwen3.5-9B the first step. First tell the user why the search for a better score has ended, then work on what the end plan costs.**

**1. The 9B question is the researcher's, not the user's.** I found no request for a second model anywhere in `process/goal_sources.md`. G-6 sets the verdict model as Qwen3.5-4B. The user's latest words point elsewhere:
- 12-29 17:00: "results that only show X beats the baselines do not end the work".
- 12-30 05:45: "왜 아직도 gga pw 기반 점수에서 더 나은 걸 못찾는 거지" (why have you still not found a better score than the GGA+PW-based one).
- 12-30 05:47: name the root gap and its solution.

A 9B replication only shows that X beats the baselines again. That makes it a choice for the user. One plain question for them: *do you want the 4B result replicated on 9B now (for example for a paper), or should the work stay on a better score or method on the 4B?*

**2. The records already explain why no better score turns up.** Each queue tried frees almost the same units as X:
- shared freed bytes 97–99 % (step 275, r3626);
- 99 % (step 293, r3775);
- 90–93 % (step 271b).

X also does not move under search: 80 real queues, best on new texts .991 [.974, 1.009] (r3823). The memory cap and the width menu nearly fix the end plan, so the order of cuts has little room to matter.

The loss sits in the last cuts:
- Stopping at half the freeable state bytes keeps KL flat at 2.7–3.2 m nats a token, while X climbs from 3.0 to 23.1 (r3763).
- X's own last cuts ruin the counter texts: X held at its last plan keeps only .18 of the uncut model's added right lines (r3759).
- The timing of cuts does matter (+22.5 / +56.2, r3830), but the right moment is already fixed by memory filling up.

That is the root gap the user asked for. No score can help much while every score lands on the same end plan. What is left to improve is what that end plan costs: the 2-bit and 3-bit state heads, which were 623 + 140 heads in step 292.

**3. Cheapest decisive test (no new search, one GPU-hour or so).** Keep X's queue fixed. Change only how the floor widths are stored, using options already on file and within the user's limits (same bytes, hardware-friendly; G-97, 12-28 12:5x):
- the write correction for mixed, changing state precision;
- dither at 2 and at 3 bit.

Measure the KL over the last half of the queue on the 40 texts not used for prices. Then:
- **Clearly below X:** this is the lever, and it matches what the user called the contribution on 12-28 09:48 (a correction formula for dynamic mixed-precision state). Take it to answers.
- **No change:** with this menu the lead is set by the menu itself. Whether to widen the menu is for the user to decide (as with key rows on 12-30 05:43); tell them so.

**4. If the user does want 9B, step 296 repeats finished work.** The 9B W4 build exists (r2049: loss +.039). The engine exact check passed (r2087). A 9B panel of 100 maths + 100 puzzle items was frozen on 12-27 (plan line 1502). The plan also judges 9B on the counters only, but D1 is judged on MATH and ZebraLogic, and step 295's own limits say "one own task, one model". What is actually missing is the 9B prices, the codec constants and the check that the uncut 9B can do the task. Use the frozen panel, not the counters alone.

**The strongest alternative** is to run 9B in parallel, since the engine is ready. That is only worthwhile once the user says yes; a lead that holds on two models still does not answer their 05:45 question.
