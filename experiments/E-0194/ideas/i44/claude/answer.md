# Judgement of the three proposals on why contributions 1 and 2 keep failing (E-0194, round i44)

## 1. The proposals

**Proposal B.** Its strongest point is a ceiling argument. No order of cuts can win more than "nothing lowered" minus the method, counted inside the method's own memory wall. What kills it is that its deciding test is already on file and does not decide. The pooled number is +1.06 [−1.44, 3.59]. The point estimate is below its 1.5 bar, but the upper end is above its 3 bar, so the result falls between its two branches. Its closing question, whether the shared pool may come in now, breaks the rule of 01-02 02:10: "왜 확장하는 형태로 하려는 거지". The part worth keeping is a scale per value row at equal bytes (410f). It is the only codec cause on file that changes nothing in the setting and has not been tested at answer level.

**Proposal C.** Its strongest point is the "forced end" mechanism. At .50, all KV and 617–674 of the 768 state heads end at 2 bit whatever the order. That explains why three very different queues score 60.7, 60.5 and 60.8 (r5263). What kills it is that its test (step 421, lowering V from 2 to 1 bit) and its follow-up both break "ㄴㄴ v 내리는 거 하지마셈". The wrong decision it names, fixing the floor and the caps on 12-27, was the user's setting. Undoing it is widening the setting, not a method.

**Proposal A.** Its strongest point is the objective mismatch. The KL the score preserves does not order answers:
- GGA's KL is 1.70× ours, yet GGA scores +3.75 points more (step 383).
- In E-0190, BDR has lower read error yet writes longer texts.

What kills it:
- **Its test measures the quantity it calls wrong.** The outcome is per-head read error and KL.
- **Its history-free form is already flat.** Choosing the rounding rule per head on Falcon gives 1.054 [.911, 1.165]. On Qwen, nearest rounding is best at every width and under both write rules.
- **Its bias premise is already unsupported.** On the read side, r20 found persistence BDR/HX 0.955.
- **Stochastic rounding already loses on answers** (E-0175: −5 to −11 points).
- **Its claim that U is "unknown" is wrong.** U is on file (section 2).

## 2. What survives

The two sides:
- **B and C:** inside the setting the user fixed, there is almost nothing left to win.
- **A:** the room is there, but KL cannot see it.

The records bound the room directly at .50, counting only answers right inside the method's own wall:
- **For any codec that brings us closer to the uncompressed model** (contribution 2): W4 alone minus the method is +1.78 [−1.17, 4.72].
- **For any order of cuts** (contribution 1): nothing lowered minus the method is +1.06 [−1.44, 3.59].
- **At .60:** W4 alone minus the method is −1.3 [−4.3, 1.6].

Both point estimates are below M = 3, but both upper ends are above it. By the rule in gap.md, the question is therefore **not resolved**. It is not closed, and it does not show room either.

What each side predicts:
- **B and C:** with more draws, the upper ends fall below 3.
- **A:** at least one task cell stays at or above 3. The candidate is maths, whose sub-cell is +13.0 [−6, 31].

So the root cause of both failures, on the records, is this. At .50, once a text runs into the wall, every rival loses it. The answers a better score or codec could win back are 1 to 2 points on average, less than the 3-point bar and less than the noise of 200 items × 2–4 draws. The forced end makes orders equal, and state fidelity buys little once texts that end are 95–100 % right.

The assumption of ours that makes it so is the objective: damage on fixed texts (KL). Inside the wall, answers are lost to texts that do not end, and KL on fixed texts does not see that. It misorders plans (35.4 vs 21.2 KL against 84.4 vs 77.0 answers). It also misordered V, the dither at 3 bit and the write correction: forecast +6 to +10, measured +2.3.

One fact is in conflict and open. On 8K maths, the share of texts ended by 8,000 tokens is:
- W4 alone: 16.5 %;
- coded at every write: 19.8–23.6 %;
- once in 9 writes: 11.5 % and 18.1 %.

4K maths goes the other way (52 against 40 to 46, on 25 items).

## 3. What to do next

Run the one stronger test that gap.md prescribes, and nothing else:
- **What:** the two ceiling rows above, at .50, on maths, puzzles and KOR. Pool the tasks at equal weight per task, as mk409 does.
- **Draws:** add more draws per item until the 95 % half-width is at most about 1.2 points. That is about 6 times the present draws.
- **Cost:** about 6 times the GPU-h of the original W4-alone and nothing-lowered runs. I could not read that number from the files here.
- **Nothing is built:** no code and no new arm.

What each outcome changes:
- **Both upper ends fall below 3:** contributions 1 and 2 are closed under the user's setting. Tell the user plainly that the cause is the setting's ceiling, not a bad score or codec, and show the numbers. No proposal should then be built.
- **The codec ceiling stays at or above 3 in a task:** contribution 2 has room. Build B's scale per value row at equal bytes in the every-write code, checked on answers, not on KL. It is killed if, inside the wall, it gains less than half of that task's ceiling.
- **The order ceiling stays at or above 3:** build the queue priced by measured damage that has been owed since 12-31, judged on answers.

Not to do now:
- V at 1 bit;
- the shared pool;
- other caps;
- A's four-arm KL replay;
- more cadence repairs.

Two earlier decisions were wrong:
- **The score work had no ceiling first.** Price after price was tested from 12-27 onward before U was measured. The ceiling queue has been owed since 12-31 05:06.
- **Step 421 was designed and started by the lead alone.**
