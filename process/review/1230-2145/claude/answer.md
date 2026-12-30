# Research review 1230-2145 (blind reviewer: claude)

## Recommendation

**Keep step 317 going, but before any of its answer runs, spend the idle cards on a reading that can credit the method: a forced answer at the cap.** Step 317 (a state head's format as bits plus queue slots, falling in one queue with the KV) is the right line for the user's contribution 2 (20:29). The weak link is no longer the method. It is that natural answers at a memory cap cannot tell a better allocation from a worse one.

Do three things, in this order.

1. **Forced answer at the cap, on saved texts (owed 3 and 6, never run).**
   - Arms: uncompressed, X, G and the settled rivals, on KOR logic at .50 and the N8 .50 maths and puzzles.
   - Replay each saved text through the arm's own schedule to its reach or its own close of thinking, whichever comes first. Then close the thinking and let the arm write the answer, with the same token reserve for every arm.
   - This is a published protocol: budget forcing in [s1: Simple test-time scaling](https://arxiv.org/abs/2501.19393) ends the thinking by force. I opened the abstract only.
   - Run p155's check first: the short answer prompt on the uncompressed model.

2. **Rivals under the same write rule on the 720 counters (owed 1), as a diagnostic.**
   - They were built at 15:07 (`fillr300.py`) and have waited on a question to the user since 17:56.
   - Running them leaves the user's settled baseline table untouched; only whether they enter the table is the user's call.
   - Without them G's +3.8 cannot be credited to anything of ours, because the fill write rule is published (PACE, LeapQuant).

3. **Step 317 d and the real queues as planned, with the reading frozen now.**
   - Report reach in tokens, KL within common reach, and forced-answer right rate apart.
   - Freeze a forecast for the real queue, not only for held plans.

**Why this and not just continuing.** Every answers test in the last six hours ended with the same sentence:

| Test | Result | What the gap was |
|---|---|---|
| Step 305 a, N8 .50 (r3913) | G − X −3.5 [−9.8, 2.8], with real-queue KL at .634 of X | Texts not ended; right among both-ended 97.1 / 97.1 |
| Step 305 b, 720 counters (r3926) | G − X +3.8 [2.0, 5.8] | Form kept and lines reached; shared lines +1.3 [−0.3, 2.9] |
| Step 306 stage 2, KOR logic .50 (r3948, r3976) | X ahead of the rivals by +1.9 to +4.8, all open | Reach only; among both-ended no rival is below X |

Step 317's forecast is KL × .81 to .97 (`fc317b.txt`), smaller than fill's × .63 to .78, which bought no answers on the main tasks. If 317 passes and goes to natural answers, the likeliest outcome is a fourth mixed reading. The forced answer removes the ending confound on published tasks for about 1 to 2 GPU-h.

**What each outcome changes.**
- **Uncompressed − X is 4 points or more with the interval above 0 on any task.** That task is the published content test the user asked for at 17:08 and 19:43. G, the (bits, slots) queue and the rivals are judged there.
- **The gap is under 2 points everywhere.** At .50 and .60 the method loses no content within reach on published tasks. The claim then stands on reach, KL to the exact state, and the counters, and the user is told this as the evaluation proposal rather than after another gate.

**Strongest alternative nobody has measured.** A two-bit matrix with no slots is the lowest floor in bytes (5,376 B a head against 7,488 B now), and reach is the only thing that has moved answers at .50. `read317.txt` has no "all 2 P1" row, and `mk317h.py` reads only total KL at held plans. The forecast gives 400 more tokens at N4 .50 and 384 at N8, but with the unmeasured 1/period law replaced by one ratio for all heads. The cheapest observation is one held-plan row (all 2 bit, period 1 and 2) added to the next 317 shard, a few minutes. It matters only if the user allows 0 slots (question 5), so I rank it behind the forced answer.

## Progress

**Six hours (15:45 to 21:45).** The last chosen direction ("room first on longer counters, exact-state replay, period a head as next candidate") was run in full.

- **Fill is the write rule on KL grounds.** Against an exact-state reference, F / X is .783 [.764, .802] at N4 and .654 [.621, .678] at N8. Prices retaken under fill give G / F .923 and .969 (r3905–r3912, step 300 e).
- **Counters, 720 lines, new texts (r3915–r3917, r3926).** Uncompressed 54.1, 8-bit fill 53.1, X 44.9, G 48.7.
- **Main tasks (r3913, r3918).** No answers from the codec; G − X is −4.5 [−9.5, 0.5] at .60.
- **Published tasks beyond maths.** Five thinking tasks, LongGenBench and Tower of Hanoi all fail their gates on the uncompressed 4B (steps 306, 307, 309). Only KOR logic passes, on 210 fresh items.
- **State / KV exchange rate (step 308, r3973–r3975).** Flat over a factor of 16, open by the frozen rule.
- **Step 317 a (r3995–r3998).** Three bit + 3 slots for two bit + 8 slots at equal bytes gives total KL × .897 [.871, .928] at 4K and .862 [.826, .901] at 8K. The 1/period law fails (about period^−.5). The row rescale is dead.

**Three days.** 12-27 and 12-28 built X and the baseline table. 12-29 showed right = ended and built the counters. 12-30 closed the order search (81 orders), found the write rule, and showed twice that a third less KL does not give more right answers at a cap.

**What the last direction left open.**
- G's lead over rivals at the same write rule.
- Equal measured peak under fill (owed 2).
- Any content measure on a published task.
- Whether (bits, slots) survives real queues. Fill's held-plan gain of 40 to 47 % became 22 to 35 % on real queues, so expect roughly half of 317 a's 10 to 14 %.

**Root cause of the stall: the tests are uninformative, not the ideas.** At a hard cap with thinking on, a closer state thinks longer and is cut by full memory, so natural right answers reward damage. The project has known this since 12-29 and holds the remedy on file. `score_history.md` §3a records forced-end readings that reversed a natural one (R197: +2.0 forced, −4.4 natural) and answer-token slips that separate plans (R194: 39.4 against 7.8). Claude's round i16 answer proposed exactly this; it was "kept, not first" and has sat in `owed.jsonl` since 19:47. Seven task gates were bought instead.

## Records missed, work bought twice, GPU time

- **Forced-end reading: opened, not applied.** It could happen because `owed.jsonl` holds claims to settle "before X is credited", not runs. One change: each owed item carries a ready spec, and a free card takes the top one.
- **Idle cards with owed work ready.**
  - `gpu_use.txt` shows 65.8 card-hours on gs14 in 24 h, about a third of eight cards.
  - Logged idle spells: 16:49 (all cards wait for round i14), 19:26 (nothing behind LongGenBench), 20:47 (cards 3 to 7 free, "no seeds or settings are run to fill cards").
  - At 20:47, owed items 1, 3 and 6 were runnable. The user asked about idle cards at 19:29 and 19:31.
  - Same cause and same change as the bullet above.
- **Two steps run against a reference that was itself damaged.** Step 300 b (r3893–r3900, void for F / X) and step 304 (r3901–r3903, gate failed) were both rerun; about 9 GPU-h by the logged allotments. The cause was that the "uncut" row used the deployed write rule. `pairsx.py` and the uncompressed row in step 305 b have since ended this.
- **LongGenBench.** It was chosen at 18:53 and dropped at 19:29 on the user's word and its own gate; small cost. The user's preference for quick tasks graded by rule is now in `goal_sources.md`.

## Uncertainties

- I did not read the chat replies or find questions 4 and 5 in `asked.jsonl`; the user may already have answered on rivals under fill or on 0 slots.
- A forced answer may sit at ceiling, because the thinking often states the answer just before it closes. That is why the uncompressed check comes first and counts as a result if it shows no room.
- Steps 317 b and 317 e (r3999–r4013) had no results on file at 21:22.
- The reach figures are the lead's CPU forecast, not measurements.
- I ran no code and wrote nothing.

```review
direction: {next: "Keep step 317 d running; on the free cards run the forced answer at the cap (owed 3, 6) for uncompressed, X, G and the settled rivals on KOR logic .50 and N8 .50 maths and puzzles from saved texts, and the rivals under fill on the 720 counters (owed 1) as a diagnostic; freeze the three-part reading (reach, KL within common reach, forced-answer right) before any 317 answer run", why: "Natural answers at a cap are signed by ending: fill cut real-queue KL to .634 of X and lost 3.5 points on the main tasks, gained 3.8 on counters by form and reach, and X's edge on KOR logic is reach only; step 317 forecasts a smaller KL gain, so without a content reading it ends in another mixed result and neither contribution can be credited", evidence: "r3905-r3912 F/X .783, .654; r3913 G-X -3.5 [-9.8, 2.8]; r3918 -4.5 [-9.5, 0.5]; r3926 G-X +3.8 [2.0, 5.8], shared lines +1.3 [-0.3, 2.9]; r3948, r3976 KOR both-ended U-X -1.1 [-7.0, 4.3], X - rivals +1.9 to +4.8 open; read317.txt 4K .897, 8K .862; fc317b.txt x.81-.97; score_history.md 3a R197, R194; owed.jsonl 1, 3, 6; log 20:47 cards 3-7 free", test: "Forced answer after replay to each arm's reach or own close of thinking, equal answer reserve, paired over 208 KOR items and 400 N8 answers: uncompressed - X and G - X", cost: "about 1-2 GPU-h for the forced answers after a short-prompt check on the uncompressed model, about 2 GPU-h for four rivals under fill on the counters; my estimates", decide: "if uncompressed - X >= 4 points with the interval above 0 on any task then that task judges G, the (bits, slots) queue and the rivals; otherwise (under 2 everywhere) content is not lost within reach at .50 / .60, the claim rests on reach, KL to the exact state and the counters, and that is put to the user as the evaluation proposal"}
blockers: []
```
