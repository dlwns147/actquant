# Research review 1226-1545

## Recommendation

**Stop testing at caps where nothing is lost, and measure what a megabyte costs below the present floor.** This is a change of operating point, not another score or schedule.

The reason is one line in `experiments/E-0194/step113_hard.txt` (line 5): on the 422 fresh hard items, the exact state with 3-bit KV throughout minus P8 at the 60.2 MB cap is **0.0 [-3.3, 3.3]** enforced. A reference with no memory limit does no better than an arm inside the cap. The cap does not bind, so no allocator can win there.

The cap does not bind because of how it is built. The scope line (`RESEARCH.md:159`) sets "no eviction, KV floor 2 bit", and the state falls off a cliff below 7 MB. The cap is therefore the floor configuration at the last token, and today's results show that floor is nearly lossless under the enforced end:

| Point | Floor arm vs reference (enforced) | Source |
|---|---|---|
| 60 MB, 8K, hard 422 | exact − PB +3.6 [0.0, 7.1]; P8 − PB over two seeds +2.0 [-0.5, 4.5] | r1252, r1302 |
| 60 MB, 8K, 410, strong code | more state bytes −0.4 [-2.9, 2.2] | r1312 |
| 185 MB, 32K, 128 maths x 2 | static signed 2-bit − 4 bit: −1.2 [-6.2, 3.5] | E-0194 log 10:53 (track kv) |
| 185 MB, 32K, 512 new maths | lowering late − static: +0.4 [-3.1, 4.1] | E-0196 r4 |

The only free resource is the spare bytes early in the text, and lowering KV when full (PM-KVQ's idea) already spends them.

### The test

Run on the 410 hard items, with HX1017, the signed code, lowering by age, and both endpoints. Keep AL at 60.2 MB (71.0) as the reference, and add caps at about −20 % (48 MB) and −30 % (42 MB).

1. **Evict the oldest non-prompt blocks when full.** This is BreadthKV at 2 bit, the user's second named baseline. Its own note says it becomes a different rival only at a tighter cap (`knowledge/literature/2610.05685.md` lines 14-15), and it has not been run since 12-24.
2. **Take the oldest blocks to 1 bit when full**, as a sign in the signed basis with a group scale. This needs one more level in `joint115.py`.
3. **Shrink the exact window from 256 to 64 tokens** at about 54 MB. The window reserves 8.4 MB, more than the whole state; the last review raised it and it was never tested.
4. **At one tight cell, cross the cheapest KV lever with the state (HX1017 vs G8).**

Arm 4 carries the one joint hypothesis I think is worth having. In a hybrid, the recurrent state already holds a lossy summary of the tokens whose KV is degraded or dropped, so state precision should be worth more once KV goes below the floor. That predicts a positive interaction. Step 115's interaction of +2.7 [-2.2, 7.6] (r1312) is unresolved at a cap where KV is still whole.

Cost is about 6 arms at roughly 1.5 GPU-h each, near the 9 GPU-h frozen for step 121.

### What each outcome changes

- **Every lever loses about 10 points or more at −20 %.** The floor is a real cliff and the user's problem exists just below it. Which blocks, layers or heads go under first is then a decision with large stakes, BreadthKV is a live rival, and the finite-error score work finally has plans that differ by many points.
- **One lever is nearly free.** The floor moves and the "best static plan" changes with it. Step down again until something binds. "This hybrid tolerates 1-bit or evicted old KV" is a result in itself.
- **The state × KV interaction is 3 points or more with its interval off 0.** This is the first joint effect on file, and the derivation should be built on it.

This needs the user's word. Arms 1 and 3 are allowed today as rival and benchmark runs. A method of ours below 2 bit needs the KV floor lifted; eviction stays excluded for our own method (`process/goal_sources.md:174`). I would ask now and run arms 1 and 3 meanwhile.

### Against continuing

Steps 116 to 122 are careful and fast, and step 117 is a clean causal result. But they explain why I7 fails, and I7 is a plan already dropped. HX1017 keeps the 55 heads, and so does the older published-form plan DB7 (50 of 55, log 14:22). A perfect 7 MB score can gain at most the room, which is 2.0 to 3.6 points on hard items.

This is the same pattern as step 111 six hours ago. Let step 122 finish, since it is running and cheap. Hold step 121 until there is a point where plans differ in right answers.

### Strongest unmeasured alternative

The hybrid-state claim above is the alternative nobody has measured. The cheapest observation is one arm: AL at 48 MB with oldest-block eviction, about 1.5 GPU-h, needing a mask and the ledger. If it loses under 3 points, the present floor is not a floor and everything else changes.

Outside work is close but has not done this:
- [DeltaS](https://arxiv.org/abs/2609.27470) uses the change in the Gated DeltaNet state to choose KV evictions on Qwen3.5-9B. It covers streaming video only, with no quantization and no reasoning generation.
- [Argus](https://arxiv.org/abs/2611.10511) reports 1.25 index bits per channel within 0.9 to 2.0 points of FP16 on its benchmarks. Its abstract shows no long reasoning tests.

So the 2-bit floor is a choice, not a law.

## Progress

### Six hours (09:45 to 15:45)

About 100 runs, steps 112 to 122, plus E-0196 opened by track kv. Both directions of the last review were taken and answered.

- **Exchange split (D1).** K8 − E7 was +11.1 [5.6, 17.2], but that compares G8 with the bad plan I7. On the good plan in identical batches, narrowing KV 1.54 MB earlier costs +0.5 [-1.0, 2.5] (r1299, NIL). A state stage is dropped for the fourth time.
- **Hard panel (D2).** Room +3.6 [0.0, 7.1]. P8 − PB was +3.6 on one seed and +2.0 [-0.5, 4.5] on two (r1252, r1302). With the strong code, more state bytes gave −0.4 (r1312). "More bytes for the state" is closed at 60 MB.
- **KV timing.** Lowering when full beat all-2-bit from the start by +5.7 [3.0, 8.3] enforced with one strong code on both sides (r1312). That static arm leaves bytes unused; arm AP, which spends them, was still grading at 15:45 (r1332). At 185 MB and 32K the same contrast against a static plan that spends its bytes is +0.4 enforced and +3.7 natural (E-0196 r3, r4).
- **Least-KL plan fails.** I7 has 0.40 of HX1017's KL and loses 7.3 points enforced at equal bytes and constants (r1281). The researcher found and settled their own constants confound within an hour (10:46 to 11:52).
- **Cause located.** The loss is slips at sure answer tokens, carried by 55 heads in both directions (r1265, r1316). First-order prices do not see them (r1304), and neither do the labels (r1331). A post hoc split shows a price on the open-loop coding error does see them, while a price on the deployed writes does not.
- **Noise finding.** Which text breaks depends on batch size; the rate depends on the plan (r1328). This affects every paired comparison across batches.

### Three days

- 12-23 and 12-24 explained HX1017 (weak writes, repeated-rounding gain, stopping).
- 12-25 gave the mean law and retention.
- 12-26 produced the first real dynamic benchmark. A fixed compensated 7 MB state with KV lowered when full matches the unlimited reference at 8K. No state schedule, state size or score of ours adds to it.

### What the last direction established and left open

- **Established:** no exchange between state and KV is worth having at 60 MB; KL does not choose the state plan; the room on fresh hard items is about 2 to 3.6 points.
- **Left open:** dynamic against a static plan that spends its bytes (AP); measured packed peak, since every byte figure is still by ledger.
- **Never acted on:** both last reviews said to change the regime if the room came in small. It did, and the work went to mechanism on I7 instead.

### Root cause

The problem as scoped is too small at the points tested. The cap is defined as the floor, the floor is near-lossless, and the state is 7 of 60 MB with a cliff under it. Ideas and throughput are not the limit: the researcher built and killed a score, five arms and six diagnostics in six hours. Each test was sound and none could move the goal.

## Uncertainties

- **Endpoint.** Under natural delivery the signs reverse: exact state − PB is −6.2 [-9.7, -2.6] and G8 − HX1017 is −4.4 [-7.0, -1.8] (`step113_hard.txt` line 3, r1302). More precision ends later. The forced answer is worth 23 to 30 points in every arm, more than any allocation effect. The user still has to choose which endpoint defines the goal.
- **Non-binding cap.** "Does not bind" rests on one seed for the exact arm, enforced end only, with a half-width of 3.3.
- **AP not read.** If AL − AP is 3 points or more, dynamic KV beats static at this cap. That is still PM-KVQ's gain, not ours.
- **Cost estimates.** I did not check how much code 1-bit or eviction needs in `joint115.py`; my cost assumes a small change.
- **What I read.** E-0194 `log.md` from 09:42 and `plan.md` steps 115 to 122, `step113_hard.txt`, all of E-0196's log, the charter goal, `gap.md`, and the BreadthKV note. I opened only the abstract pages of the two papers. I opened no raw generation files and ran nothing.

```review
direction: {next: "Move the benchmark below the present floor: on the 410 hard items at about 48 and 42 MB (AL at 60.2 MB as reference), run oldest-block eviction (BreadthKV at 2 bit, the owed rival), oldest blocks to 1 bit in the signed code, a 64-token exact window at about 54 MB, and the cheapest KV lever crossed with state HX1017 vs G8. Ask the user to lift the 2-bit KV floor for our own method. Let step 122 finish; hold step 121.", why: "At 60.2 MB / 8K the unlimited reference equals an in-cap arm, and at 185 MB / 32K static strong 2-bit is within about 1 point of 4 bit and of late lowering under the enforced end. The cap is the floor and the floor is near-lossless, so no allocator can win there; steps 116-122 explain a plan already dropped, with at most 2-3.6 points to gain.", evidence: "E-0194 step113_hard.txt lines 3-5 (EE - P8 0.0 [-3.3, 3.3]; EE - PB +3.6 [0.0, 7.1]; natural EE - PB -6.2); r1302 (+2.0 [-0.5, 4.5]); r1312 (state -0.4 [-2.9, 2.2], timing +5.7 [3.0, 8.3], interaction +2.7 [-2.2, 7.6]); r1299 (+0.5 [-1.0, 2.5]); r1281 (KI - KC -7.3); r1316 (55 heads); E-0196 r4 (D - S +0.4 [-3.1, 4.1]); RESEARCH.md:159 (no eviction, KV floor 2 bit); knowledge/literature/2610.05685.md lines 14-18 (BreadthKV not run, differs only at a tighter cap)", test: "First arm: AL at 48 MB with oldest non-prompt blocks evicted when full, against AL at 60.2 MB, enforced and natural, paired; then 1 bit, the short window, and the 2x2 with state bytes at the tight cell.", cost: "About 1.5 GPU-h for the first arm, 8-10 GPU-h for all six, if 1 bit and eviction are small changes to joint115.py (not checked).", decide: "If every lever loses about 10 points or more at -20 %, the binding problem is just below the floor: build our allocator there against BreadthKV and the best static plan, and resume the finite-error score work on that target. Otherwise, if a lever loses under 3 points, the floor moves: adopt it as the new static baseline and step the cap down until it binds. If state x KV interaction is 3 points or more with its interval off 0, base the joint derivation on the state covering degraded KV."}
blockers: []
```
