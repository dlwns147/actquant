# Research review 1230-1545 (blind reviewer: claude)

## Recommendation

**Keep step 300 running to its frozen reading, and add two things beside it now: fill in the rivals, and the rounding period as a priced unit.** Step 300 swaps the state's write rule from rounding at every write ("each") to rounding once in 9 writes ("fill"). The slot count, and so the period, is still a constant nobody chose.

1. **Run the rivals with fill as soon as F / X passes.** They are built and held (log 15:07): PM-KVQ on a plain 8-bit state and on GGA+PW mean 5 bit; add a fixed 4-bit and 3-bit fill state. Run them on the counters at .50 and .60.
   - Fill is published, so any rival may use it. CHARTER §1.1 names PACE among the state methods to beat, so this is an owed baseline, not an optional check.
   - Under fill a whole state at 4 bit costs 4.66 m nats a token against 75 under each, and 3 bit costs 12.9 against 49 (`read300a.txt`). A fixed 4-bit fill state frees half the state from token 0 almost free.
   - Fill may therefore help the fixed-state rivals more than X. Whether X's criterion still leads once everyone has fill is the question the goal is judged by.

2. **Measure damage against period on held plans.** `code/meas299b.py:9` already reads `PER` from the environment, so no build is needed.
   - Arms: all heads at 2, 3, 4 and 6 bit, plus X's last plans at 4K, 8K and 16K, with PER 2, 3, 5 and 9, on the same 8 texts as step 299.
   - The slots are bytes: 264 B × 768 heads × 8 = 1,622,016 B a row, about 23 % of a 7 MB state and about 30 % of the all-2-bit floor.
   - If wide or fast heads lose little at PER 3 to 5, their slots become the cheapest cut in the queue, taken before any KV cut. It is also a head-level lever that lowers the floor's bytes without pruning or token positions; at .50 the remaining answer room is reach.
   - My estimate: half the slots is about .8 MB a row, roughly 170 more tokens of 2-bit KV. That is modest (key rows gave about 590).

**Why this is the direction.** The user asked at 13:58: "왜 손실이 저장할때만 생기는 거지? 그걸 비트로 보상이 안되나? 저장 손실에 대한 근본적인 해결책이 뭔데?" I found no written answer to the bits part in the log, though I did not read every chat reply. A price of bits against rounding frequency, per head, in the same queue as KV, is that answer.

It is also the first place where a derived cost model can hold (G-32). Under fill the gradient price forecasts measured KL at .90 / .95 / .97 at 6 / 4 / 3 bit; under each it was 5 times low at 4 bit and ordered 4 and 3 bit wrongly (r3877, log 14:54). So the model can be tested directly:

- **Slow heads** keep content in the stored matrix; damage should fall about as 1 / period.
- **Fast heads** keep content in the exact slots; they should need only as many slots as their memory length, almost whatever the matrix width.

The PER sweep confirms or kills that shape in minutes.

**Against continuing as is.** Step 300 alone (F / X, G / F, counters FH / FK) will show that a published write rule helps X. It cannot show that anything of ours is better, and the lead already forecasts G / F at .97, "fails by a hair" (`mk300g.py:5`). Without item 1 the result does not bear on the goal; without item 2 no candidate of ours follows it.

**Strongest alternative nobody has measured.** Claude's shock-at-the-cut test from round i12 (76 slow heads at 2 bit from the start, against cut at token 1,024) is kept in `plan.md`. I rank it below the PER sweep: under fill the slow 2-bit heads did gain (mix .711 against fill .598, r3857), so the puzzle it was meant to explain has shrunk. It is worth about 0.5 GPU-h only if 2 bit stays 1.5 times over its price after the sweep.

## Progress

**Six hours (09:45 to 15:45).** The last chosen direction (D1 + D2) was run and answered within 45 minutes.

| Test | Result | What it settles |
|---|---|---|
| Round 2 of step 294 and its held-back check (r3811–r3828) | Two directions pass Holm; on held-back texts none is 3 % below X (.991 to 1.021) | The loop ended by its rule |
| D1, a queue chosen per text | Best queue a text, read on its other blocks, 1.011 [.964, 1.050] (log 10:09) | Averaging over texts hid no gain |
| D2, X against its own end widths from token 0, counters (r3829, r3830) | +22.5 [18.9, 26.2] at .60, +56.2 [53.1, 58.9] at .50 | Gradual lowering pays in content; the fixed plan is X's own, not the best static one |
| Steps 296, 298, 298b | 76 slow heads at 2 bit cost 3.4 times their price; corrected in a real queue .989 [.975, 1.003] | Retired; 81 orders, none 3 % below X |
| Step 301 (r3865–r3872) | Learned whole-plan price for the late half: 1.02 to 1.32 of X | That form of the whole-model score ends |
| Step 299 (r3857–r3864, r3873, r3874) | Fill against each at X's last plans: total KL .598 at 4K, .531 at 8K, .380 at 16K; control without the write correction level (.976 to 1.031) | Rounding at every write is the cause; the correction is not |
| Step 300a (r3877–r3884) | Gradient price valid under fill | The score failed because of the write rule |

Step 300b (r3893–r3900) and the counters runs (r3890 at .50, r3891 at .60) are in flight. r3891 and six replay parts have returned with all checks passing; no grade is on file yet.

**Three days.** 12-27 and 12-28 built X and the baseline table. 12-29 showed that right meant ended, and built the counters. 12-30 morning closed order and price. 12-30 afternoon found the first lever in three days that moves KL by tens of percent, against 1 to 2 % from 81 orders.

**Left open by the last direction.**
- Goal (a) against the best static plan under fill is untested.
- Fill is untested in answers.
- Equal measured peak is untested for fill: the engine still allocates the old queue beside the ring (log 15:07).
- All of it is one model.

**Root cause of the stall.** What was known did not reach the choice. E-0187's arm Q9 halved forced KL at equal bytes on 12-22. It was dropped because maths and puzzles fell 1.7 [−4.1, .6], every lost item a text that had not ended. The user ruled on 12-29 15:1x that ending is not what allocation is judged by. Nothing reopened the decisions that had been closed on that yardstick, so two more days went to prices built on a write rule that breaks the first-order price. The three reviews before this one, mine included, did not find it either; the user's questions at 13:44 did.

## Records missed, GPU time lost, and the one change for each

- **Q9 closed on a retired yardstick.** About a day and a half and roughly 15 GPU-h of price search (steps 293, 294, 298, 298b, 301) came after the ruling that should have reopened it. It could happen because closed items in `score_history.md` and the graveyard do not name the measure that closed them. One change: each closed item carries its closing measure, and when the user retires a measure, every item closed by it is listed and re-judged the same hour.
- **gs14 idle about 2 hours on all 8 cards (11:46 to 13:53), about 16 card-hours.** The lead misread the site rule about 9B weights and logged "nothing else ready would change a decision" (log 11:46, admitted 13:44). The same pattern was named in the last two reviews. One change: `plan.md` always names one independent run that is ready; today that would have been Q9 on held plans.
- **The turn to the 9B.** It was the lead's alone, although p144 (all three models) had put it second; my last review also recommended it in parallel, which was wrong against the user's words of 05:45–05:47. About 1.7 GPU-h ran (r3841, r3843) and the rest was cancelled. The user's rule of 13:47 already ends this.
- **Three launches failed in tests rather than in the engine** (r3853–r3856, r3876, r3888). They cost minutes each. The CPU self-test did not call `main()`; make it do so.

## Notes on the running step

- **The frozen span is stated two ways.** `mk300g.py:2` says KL from X's first cut to the end; `read300g.py:14` labels the last half as frozen. Say which one decides before the numbers are read, and tell the other beside it.
- **Reference cut.** `read300g.py:17` sums to the end of the text. In step 294 the reference row's own K cut in the last block moved a ratio by about 1 % (.984 to .974). That is harmless for the .90 bar and the same size as the margin on the .97 bar. I did not open the fG specs to see whether their reference row is clean; check before reading criterion (2).
- **Fill may lengthen maths texts.** Q9's only losses were texts that did not end. At .50 that means more texts stopped by full memory, so N4 / N8 answers can fall while the counters rise. Before any maths run, freeze how that is told: ended by itself %, length against the uncut model on the same item, and right among ended.

## Uncertainties

- Step 299 is held plans, 8 maths texts, KL. Real queues hold the last plan only briefly; the earlier plans' 13 to 21 % is nearer to what a whole text will show (the lead says so, log 14:09).
- The reach figure for halved slots is my arithmetic from the ledger, not a measurement.
- I opened the [PACE abstract](https://arxiv.org/abs/2610.29545). It describes rounding every few tokens from a buffer and keeping the longest-retaining heads at 8 bit. It does not say whether the period is per head, and it does not mention KV. That the period is global, and LeapQuant's details, are the project's reading; I did not open LeapQuant.
- A per-head period may turn out level with a uniform one. Then fill is a published part of the method and the claim stays the joint criterion.
- I ran no code and wrote nothing.

```review
direction: {next: "Finish step 300 on its frozen rule; beside it (1) run the held fill rivals (PM-KVQ on a plain 8-bit, GGA+PW mean 5, fixed 4-bit and 3-bit fill state) on the counters at .50 and .60 as soon as F / X passes, and (2) run a period sweep on held plans (PER 2, 3, 5, 9 at all-2/3/4/6-bit and X's last plans) to price slots against bits per head in the one queue", why: "Fill is published (PACE, LeapQuant) and makes a fixed 4-bit state nearly free, so X's lead must be shown again with fill on both sides; the period is the only untested head-level unit, it answers the user's 13:58 question (bits against storing loss), and the gradient price is now accurate enough to derive and test a cost model (G-32)", evidence: "r3857-r3864 fill/each total KL .598 / .531 / .380 at 4K / 8K / 16K last plans; r3873-r3874 control .976-1.031; read300a.txt fill price .90/.95/.97 of measured at 6/4/3 bit, 1.49 at 2 bit, measured 4.66 vs 75.13 m nats at 4 bit; 81 orders none 3 % below X (steps 294, 298b); r3865 split queue 1.02-1.32; meas299b.py:9 PER; ring 1,622,016 B a row; log 15:07 rivals built and held", test: "PER sweep on the 8 texts of step 299, plus X-fill against the best fill rival in right lines on the counters at .50 and .60, 100 texts, paired", cost: "about 1-2 GPU-h for the sweep (15 min wall on 4 cards), about 0.5 GPU-h an arm for 4 rivals x 2 caps = 4 GPU-h; my estimates", decide: "if the best fill rival comes within the paired interval of X-fill at .50 then the gradual criterion has no lead under fill and the work moves to the (width, period) price alone; otherwise X-fill is the method and, if damage at PER 3-5 for wide or fast heads is within 10 % of PER 9, slots enter the queue as units and are tested on real queues against G (bar 3 % KL, then +2 points on the counters); if the sweep shows no head class tolerating a shorter period, the period stays 9 and fill is a published part, not a claim"}
blockers: []
```
