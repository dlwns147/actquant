# Research review 0102-0900 (blind reviewer: claude)

## Recommendation

**Measure what the state's write rule does to text length before any cut, against the exact state in our own engine, and settle the write rule for all hybrids from that.** This is the first test of the step the researcher already named at 08:10: contribution 2, the loss from coding the state at every write.

Why this test first:

- **Length is what moves every main-table number.** Plans that differ by 7 points in natural answers at 8K .50 are level at a common deadline (0.0 [-4.0, 3.8], step 426). A perfect item-by-item choice between four orders wins only +0.75 [0.12, 1.50] by content (step 427).
- **The one cure with measured size was rejected on length alone.** Once in 9 writes cuts KL to .39–.50 (steps 377, 417, 418) and gives 49.5 against 46.0 counter lines, with uncoded at 50.2 (step 405, r5253). It was not adopted because 8K .50 fell -7.25 [-11.8, -2.5], all of it texts that end later, with right where both end at +0.68 (r5207).
- **That rejection rests on one cell and two draws.** Gaps of this size have shrunk on new draws three times: step 396 (+3.5 to +1.25), steps 404/406, and Og itself (62.0 to 60.5).
- **Nobody knows which rule departs from the model.** No record shows text length under the exact state in our engine on the main tasks. Owed 89 asked for that arm and was dropped when its condition failed (log 01-01 20:10).
- **The published sign is the opposite.** "Lost in Rounding" (2611.12127, abstract opened) says nearest rounding of the state makes five of six hybrids reason longer. Here the rule with more rounding ends earlier.

**The test.** Qwen, 8K maths and puzzles, nothing lowered, no cap, 100 slots, four draws, KV at 4 bit in all arms:

| Arm | State |
|---|---|
| E | exact (uncoded) |
| W1 | 8 bit, coded at every write |
| W9 | 8 bit, coded once in 9 writes |

Freeze the reading first: share ended by Og's first-cut token, paired median tokens to end, right among ended, and right at target length. Cost is about 8 to 12 GPU-h by my estimate from step 426's run sizes, under two hours on the eight free cards.

**What each outcome changes**

- **W1 ends earlier than E, and W9 is level with E.** Every-write coding shortens thinking, an effect of the kind the user ruled out of credit on 12-29. Once in 9 becomes the single write rule on every hybrid (Falcon already uses it, step 398). State codes are then judged at matched length, on lines both wrote.
- **W9 ends later than E.** The published cure has a defect worth 5 to 7 points at 8K .50. Finding it is a contribution 2 problem with answer-sized room, the first in three days.
- **All three are level within 3 points.** The -7.25 was draw noise. Adopt once in 9 for its counter gain, and read no two-draw gap under about 8 points without four draws.

**Against continuing.** The present course is to wait for this review or the user's answer to question 11. The test does not depend on that answer and gives it numbers.

**Strongest alternatives.**
- Codex's 2 x 2 of the write rule before and after the first state cut (12 to 24 GPU-h) has never been run. Its forecast of -5.6 comes from the same two draws, so this test decides whether that forecast stands.
- The ceiling run I proposed in i48 comes half free: W1 is "nothing lowered" at 100 slots with four draws, the matched arm step 426 z lacked.
- A score that prices length is the user's call and needs no observation before they answer.

## Progress

**Six hours.** Nothing advanced in contribution 1 or 2; the window closed questions.

- D on a plan's own text fails where KL fails (step 423).
- Agreement of a plan's own answers is parked (step 426).
- Both models gave no state code with a 3-point forecast (c185).
- The saved orders are closed for content on maths and puzzles (step 427); KOR is open without a sign and with little power (step 428).
- Equal measured peak was met at .50 on the whole task set, +5.53 [1.72, 9.52] over PM-KVQ on the 5-bit form, by reach (step 420).

**Three days.** The room for any order has been bounded four ways at about one point:
- .60: nothing lowered minus the method is -1.17.
- Qwen counters: all cuts cost -0.1 / +1.0 lines (step 399).
- Falcon: cuts cost +0.7 (step 400).
- Item oracle: +0.75 (step 427).

What earns the lead is lowering one unit at a time only when needed (+2.7 to +4.6 lines, two hybrid families). The measured content loss sits in the starting codes.

**The last direction.** I did not read the 0102-0345 review; `last.md` holds the older 1231-2145 one, so this rests on the log and `decisions.jsonl`. The choice was to derive an update-preserving rounding rule. It produced no rule, and owed 101 showed that re-coding the old matrix dominates (.42), not the new write.

**Root cause.** The verdict readout is natural right at .50, which is almost wholly when a text ends, and ending is not credited. So no step in either contribution can pass its bar, and a more faithful state code is punished. At .60 the method already equals the uncompressed model (step 408), so nothing is left to win there either.

## Records missed and GPU time

- **A length loss was used to reject once in 9, while length gains are refused credit.** The decision rule in step 399 d has no exact-state reference for length. One change: any verdict that turns on endings carries the exact-state arm's length beside it.
- **About 30 card-hours without work.** Four cards were free from 04:47 and the 16K runs needed about 0.9 h, so I take all eight as free from about 05:40 to 09:00. The step 426 reader filled the login node from 05:35 to 07:29 and delayed the 16K reading about two hours; that is repaired (float32, 2 GB cap). The rest is the rule that nothing starts before a round, which was right here.

## Uncertainties

- I did not check whether the engine can run an exact state on the main tasks at 100 slots; counters ran uncoded in step 399 c.
- I did not check the remaining E-0194 GPU budget.
- I ran no code and wrote nothing.

Source: [Lost in Rounding, arXiv 2611.12127](https://arxiv.org/abs/2611.12127)

```review
direction: {next: "Qwen 8K maths and puzzles, nothing lowered, no cap, 100 slots, four draws, KV 4 bit: exact state (E), 8-bit state coded at every write (W1), 8-bit state coded once in 9 writes (W9); read text length before any cut, then fix one write rule for all hybrids", why: "Length decides every main-table gap and is the sole ground on which the one state cure with measured size (once in 9: KL .39 to .50, counters 49.5 against 46.0) was rejected; that rejection is one cell on two draws with no exact-state length reference, and the published sign (2611.12127) is the opposite", evidence: "E-0194 log.md: r5207 (8K .50 -7.25 [-11.8, -2.5], right where both end +0.68), r5253 step 405 (49.5 / 46.0, uncoded 50.2), steps 417 and 418 (.38 to .42), step 426 (right at common deadline 0.0 [-4.0, 3.8]), step 427 (+0.75 [0.12, 1.50]), step 408 (method at .60 level with W4 alone), step 396 (+3.5 to +1.25 on new draws), owed 89 dropped 01-01 20:10", test: "E, W1, W9 on the same items: share ended by Og's first-cut token, paired median tokens to end, right among ended, right at target length; reading frozen first", cost: "about 8 to 12 GPU-h (reviewer's estimate), under 2 h on 8 cards", decide: "if W1 ends earlier than E and W9 is level with E then once in 9 is the write rule on every hybrid and state codes are judged at matched length; if W9 ends later than E then find the lengthening defect of the delayed fold as the contribution 2 problem; otherwise (all level within 3 points) adopt once in 9 for its counter gain and require four draws before a two-draw gap under 8 points is read"}
blockers: []
```
