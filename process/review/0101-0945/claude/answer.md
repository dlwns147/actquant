# Research review, 01-01 09:45 (blind reviewer: claude)

## Recommendation

**Stop testing finer parts of the decision rule on Qwen's maths and puzzle cells. First measure where the loss is, part by part, on the one readout that measures content: the counters task.**

Let steps 396, 397 and 398 finish, since they are already on cards. Start no new Qwen main-task arm for a price, order or rate until the two observations below are in.

**Why.** In three days every fine part was tested in answers and returned nothing, "open", or "by ending":

- Our head price adds nothing (r5085, r5120).
- The exact exchange rate between state and KV is one-sided only (r5120).
- The rounding variants lose to nearest on Qwen (r4947, r5149).
- The KV price gives +3.5 [0.7, 6.4], all from texts that end, and nothing on counters (r5142, r5132, r5153).

The instrument explains this better than the ideas do:

- **Main tasks measure ending.** Ended texts are 95 to 100 % right in every arm. Inside the rival's reach, arms with a fifth more memory are not better (`room50.py`, r4976), and 400 rows detect about 4 to 6 points against a bar of 3.
- **KL on given texts orders plans against the answers** (r5109: 1.70 the wrong way).
- **Counters do measure content, and the room there is large.** Uncompressed is 53.9, nothing lowered is 53.1 (r3917), and the method is 45.6 at .50 and 47.0 at .60. That is 7 to 8 lines lost, against a bar of 1.9 and intervals of about ±1 for 0.5 to 0.8 GPU-h an arm.
- **That loss has never been split by part for the present method.** Round i31's authors were told the room was "1.5 to 2 lines" (`ideas/i31/claude/facts.md` item 3; corrected in the log at 07:06, after the answers were in).

**Two hints on file about where the 8 lines go:**

- **KV lowering alone may make most of it.** PM-KVQ on an untouched 8-bit state scores 46.4 at .60 (r4928), against 53.1 with nothing lowered. That arm cuts all units at once, so the figure is confounded.
- **The state code is the only part that ever showed content.** Our whole state code over the plain one gave +2.53 [0.90, 4.23] lines at .60 (r4928). The once-in-9 arm stood at 50.9 against 47.0, though those arms are not matched. Contribution 2 was then closed on main-task ending (step 376) and on held-width KL (step 394), the two readouts that cannot see content.

**Cheapest decisive test (about 5 GPU-h, plus one CPU reading).**

1. **CPU, free.** From r996's saved outputs (uncompressed, 2 seeds), class items by one seed and read the other. What share ends inside each class's target length, against the method's 66.8 at .60? This bounds the main-task ceiling without a new row; the uncompressed W4 row itself has waited on the user since 12-28.
2. **Counters, Qwen, .50 and .60, 100 texts.** Run the method against three diagnostic arms, reading lines right, lines both wrote, and first-corruption hazard:
   - its KV cuts with the state held at 8 bit;
   - its state cuts with KV held at 4 bit;
   - the method with the state coded once in 9 writes, at the same widths.
   
   The first two exceed the cap on purpose: they are ideal replacements, not rivals.
3. **The same split on Falcon-H1R**, once step 398's room line is read.

**What each outcome changes.**

- **The state part is 1.9 lines or more and once-in-9 returns as much:** contribution 2 reopens, judged on content, with its cost in puzzle endings (r3918: −10.1 on puzzles) told beside it.
- **KV carries it:** at the allowed unit the order is worth at most about 2.6 lines (shuffled KV units, facts item 4). The rest is the 2-bit KV code or token position, both barred by the user, so they get a sized question instead of more arms.
- **r996 shows the uncompressed model ends clearly more texts than the method at .60:** the main tasks have room there. It comes from the start codes or the cuts, and the nothing-lowered row separates them.
- **r996 shows no such gap:** Qwen's main tasks are closed for method work, and the effort moves to H1R.

**Against continuing.** Steps 396 and 397 can confirm a 3-point ending effect on puzzles. By the researcher's own reading (p190, point 2), that is told as finishing and credits nothing without content evidence, which the counters deny at both caps.

**Strongest unmeasured alternative.** A second hybrid where the state is a larger share of memory. Step 398's room line on H1R counters is the cheapest observation and is already running.

## Progress

**Six hours.**

- The method became simpler and more honest: one queue, GGA+PW's published head cost, plain code.
- The table is complete at .50 and .60 (r5128): it leads every PM-KVQ form at .50 and has no lead over the 5-bit form at .60 or .70.
- On counters, cutting KV one unit at a time is worth +2.52 [1.19, 3.82] lines (r5144), the one content gain shown for allocation.
- Rounding is closed on Qwen (r5149).
- H1R was put back after a reader fault (r5148 corrected at 09:03).

**Three days.** The queue, the order search, once-in-9, the stored-path price and the rounding rule each produced a KL gain and no answers.

**The last review's chosen test** (the correction-free arm, then the rounding grid) settled that the counters lead is the schedule, not the code or the head score. It left the size and place of the remaining loss unmeasured.

**Root cause.** Tests are run on readouts that cannot show the thing tested, and the ceiling is not measured before the part is built.

## Records missed, work bought twice, GPU time

- **A gap dissected before it was replicated.** Step 385's crossover (about 3 GPU-h) took apart a 6.2-point gap that stood on one pair of draws. The redraw gave 59.0 against 62.0, and the pooled loss became −1.1 [−3.8, 1.6]. It could happen because the 03:57 choice acted on one cell of a pooled rule. One change: a fresh draw before any cause arm.
- **Facts sheets written from memory.** The i31 sheet understated the counter room (1.5 to 2, not 7 to 8), and `facts376.md` missed step 305. One change: build each facts line from `results.jsonl` by arm.
- **H1R out for about 30 hours** because a gate reading "not written" was not checked against one text. The researcher has already recorded that lesson.
- **Launches refused twice by a full disk** (02:30 and 07:43 to 08:01). One change: a free-space preflight in the launcher.
- **`gpu_use.txt`:** 36.4 of 174.4 gs14 card-hours lost in 24 h. The largest item, `k371c.sh` (7.0), was repaired by step 381.

## Uncertainties

- I did not check that r996's items cover the present classes; it also used 16-bit weights and the old prompt.
- The 46.4 figure mixes KV lowering with all-at-once cutting.
- Counters are the project's own diagnostic, one sample an arm.
- About 210 GPU-h were left at 06:54; at the present rate that is under two days.
- I opened no outside paper and ran no code.

```review
direction: {next: "Let steps 396, 397, 398 finish; start no new Qwen main-task arm for a price, order or rate. Size the loss by part first: a CPU reading of r996 for the main-task ceiling at .60, and on counters (.50, .60; Qwen, then Falcon-H1R) the method against its KV cuts with the state held at 8 bit, its state cuts with KV held at 4 bit, and the state coded once in 9 writes at the same widths.", why: "Every fine part tested in three days returned nothing or an ending effect, because main tasks score ending (ended texts 95-100 % right, room inside reach 0-2 points against a bar of 3) and KL orders plans against answers. Counters measure content, show 7-8 lines lost to the uncompressed model, and that loss has never been split by part; idea authors were told it was 1.5-2.", evidence: "E-0194 log.md: r5085, r5120 (head price, rate); r5142, r5132, r5153, p190 (KV price +3.5 [0.7, 6.4], all ending, counters -0.28, +0.82); r5109 (KL 1.70 against answers); r4976 room50; r3917 (nothing lowered 53.1), 07:06 (uncompressed 53.9 vs 45.6 / 47.0); r4928 (PM-KVQ on 8-bit state 46.4 at .60; our state code +2.53 [0.90, 4.23]); r5144 (one at a time +2.52 [1.19, 3.82]); r996; ideas/i31/claude/facts.md item 3", test: "Counters, 100 texts a cap: lines right, lines both wrote and first-corruption hazard for the three diagnostic arms against the method; beside it, share of r996's second-seed texts ending inside each class's target length against the method's .60 rows", cost: "CPU minutes for r996; about 5 GPU-h on Qwen (6 runs of 0.5-0.8 h), about the same on H1R after step 398's room line (reviewer's estimate)", decide: "if the state part is >= 1.9 lines above 0 and once-in-9 returns as much, then reopen contribution 2 on content, with its cost in puzzle endings told beside; if KV carries it, then allocation at head unit has at most about 2.6 lines and the user is asked about the 2-bit KV code or token position with these sizes; if r996 shows the uncompressed model ending clearly more texts than the method at .60, ask for the nothing-lowered row; otherwise close Qwen main tasks for method work and move the score tests to H1R"}
blockers: []
```
