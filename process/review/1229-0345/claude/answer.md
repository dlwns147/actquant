# Research review 1229-0345

## Recommendation

**Treat step 239 as a fault of the write rule first and a fault of the price second. Test on the CPU harness you already have whether rounding the state less often removes the build-up at the same bytes, before building the level price alone.**

**What step 239 really shows.** `longrun239.log` reports the squared state error over the state's own energy after 2,048 writes, and the read error beside it:

| L0 head 17, deployed code | State error / state energy | Read error / true read |
|---|---:|---:|
| 6 bit | 0.44 | 0.04 |
| 4 bit | 18.0 | 1.99 |
| 3 bit | 10.2 | 1.81 |
| 2 bit | 5.2 | 1.64 |

A head whose read error exceeds 1.0 is worse than a head that is deleted. So this is not only "4 bit is mispriced": at every width X actually ends in (2 and 3 bit), these heads carry more noise than signal. The gain column shows the signal mostly survives (slope −0.09 at 4 bit), so the damage is added noise, not lost content.

**Why the write rule has the larger ceiling.**
- **The price can only route around the level.** A level price makes heads jump 6 → 3 or 6 → 2. X already never puts heads 16 and 17 at 4 bit (p116), and the lead's own forecast for the price is 626 → 420 nats and +4 points (`c171/mine.md`).
- **The level itself is set by how often you round.** Rounding once and then writing exactly gives a read error of .0006 against .23 (heads239a, 4 bit). The lead's formula is level = noise a write × life of the noise. The number of rounding events is a third factor nobody has moved.
- **The engine rounds at every token although it already holds a queue of 8 exact writes** (`c171/PROMPT_body.md` line 1). Merging the 8 queued writes in one rounding every 8 tokens makes one eighth the rounding events at the same peak bytes. If noise per event is roughly independent of update size, the level falls about 8 times.
- **It may also cover the other known failure.** A merged update is larger than the step more often, so fewer small writes are lost. That is the "weak writes" problem the write correction exists for (log 12-28 08:03).
- **It fits what the user asked for.** It is a finding about lowering state bits and how it is handled (08:41), it is derived rather than hand-set (07:54, 07:58), and it adds no forgetting. `c171` question 2 already asks for "changing the write itself so noise does not pile up at the same bytes".

**The cheapest decisive test (CPU, minutes).** `longrun239.py` runs 48 jobs × 4,096 writes in about 2.5 minutes. Add two arms and one print:
1. **Arm m8:** round only every 8th write, merging the queue at once (and m4, m16 for the slope).
2. **Arm f:** row and column scales frozen at the cut, or tied to the unrounded reference. This is the published fix of 2610.15139 and the rival to beat.
3. **Print the scale of heads 16 and 17 over the writes at 4 bit.** If the scale grows with the error, the mechanism is the published scale–state feedback, not a new one.

Use recorded writes of at least 8 real texts, not one text repeated. Repeated inputs repeat the keys, which overstates "directions no key touches". Include the 98 dear third-quarter heads of step 225 (3 bit −36.5, 4 bit −24.5 puzzles), because they are where X really loses.

**What each outcome changes.**
- **m8 cuts the read error at tokens 1,024 to 4,096 by 3 times or more at 3 and 4 bit:** rerun step 239's cells with the rule (419 nats for heads 16 + 17 at 4 bit, 852 for all at 4 bit). Then one fork of the 98 heads at 3 bit, then X against X + rule at N8 .60, where X has no lead over the mean-5 rival (step 214).
- **Arm f does as well as m8:** the fix is published; use it in all arms and keep the level price as the contribution candidate.
- **Neither helps:** the lifetime account is wrong as stated; go on with the price-only route against step 240's rows.

**Against continuing unchanged.** Step 240 (r3410 to r3425, running) is valid and should finish: its rows are the test bed for any price. But step 240 only corrects X's price where rows contradict it. It cannot lower the level the end state sits at.

**Strongest alternative nobody has measured.** That is arm f above; the scale print costs nothing and decides whether it is worth a GPU run.

## Progress

**Six hours (21:45 to 03:45).** About 16 steps ran, most with a frozen rule and a forecast written first.
- **Step 224 (XW) pays, but is not a method.** N8 .50 79.5 against 58.2 (+21.2 [12.8, 29.8]); N4 .60 91.8 against 75.2. It costs long puzzles (−16.5 at N8 .60, −22.0 at N16 .50), and the free split showed the gain is the early cut itself (+29.0 [24.0, 34.2] by token 5,120).
- **Step 214 is complete.** At .50 X leads every rival at every length; at .60 the mean-5 fixed state stays 0.0, +4.5, +2.5 behind, no lead shown.
- **No new score form survived.** Step 227's frozen primary failed (1.07, needed 2). Entropy passed the hP / hQ forecast, then none of six forms passed step 234. On step 235's eight unseen sets plain forward KL scored .905 against .952 for the best new form.
- **X's gradient price is right where damage is small and wrong where it is large.** It orders the unseen sets at .05 (step 235), yet beats the fitted price by 68 to 339 % at 2 to 6 MB and loses by 23 to 29 % at 8 MB and at the end state of .50 (step 236b).
- **Step 239 found the mechanism.** Heads 16 + 17 of layer 0 cost 9.8 / 419 / 138 / 53 nats at 6 / 4 / 3 / 2 bit, and layer 0 makes 85 % of the uniform 4-bit damage.

**The last chosen direction** (step 227, then D3's control if needed).
- Established: likelihood loss on given text cannot separate harmful from harmless cuts, also at recall tokens.
- Established: D3's control was answered for free by early228.py.
- Left open: why harm tracks lost certainty. Step 239's noise level is the first account that could explain it; nobody has yet checked it against the nine sets.
- Never tested: 2612.12939's horizon correction, owed since the 15:45 review.

**Three days and root cause.** From 12-26 to 12-28 the project searched for a better price of a cut while taking the cut's damage as given. Step 213 (state loss grows 1.45 times over 10K tokens, KV flat), step 225 (4 bit not safe) and step 236b (price fails where damage is large) are all the same fact seen from the price side: the state's error is a level reached in closed loop, not an error made at the cut. The chain was weakest at cause → idea: the codec was held fixed while the score was varied nine times.

## Records and time

- **A record on file bears on the novelty claim.** The log cites 2610.15139 three times as "known in kind" (lines 826, 2058, 4718). Its abstract says INT4 that keeps recall early "destroys it a thousand steps later", that a learned allocation collapses onto the first layers, and that tying the scale to a reference removes the norm explosion but recovers only 1.8 of 5.4 nats. That is step 239's time course and layer-0 finding. What may still be yours is the reversal in width (fewer bits end with less error), the lifetime account, and a write rule for mixed, changing precision. The 03:45 entry's "to check: prior work" should start there.
- **Step 236a → 236b bought a partly foreseeable answer (about 14 GPU-h requested).** The fit rows cost 180 nats at the median; the plans it then ranked cost 10 to 40. The fit called 6 bit free and lost by 68 to 339 % at 2 to 6 MB. The one change: before a fit is sent, print the damage range of the training rows beside the range of the plans it will rank.
- **Launcher slips cost little.** r3362 to r3369 died on a slot default (parts 1 to 3 ran up to about 50 minutes), and r3311 to r3313 used the wrong runner (seconds).
- **Four readings were corrected within the hour by partner reads** ("keys broken", "the deduction survives", "additive", "not bias"); no GPU time was lost.

## Uncertainties

- I did not read the codec far enough to confirm that the scales are recomputed at every write; the scale print settles it.
- I read only the abstracts of 2610.15139 and 2609.39185. My search found no work on deferred or block merging of a quantized recurrent state, but that is one search, not a prior check.
- Block merging at equal bytes means the queue holds 1 to 8 exact writes instead of always 8. If the newest 8 must stay exact, it needs a queue of 16, about 2 KB a head more.
- The 8-times forecast assumes noise per rounding event does not grow with the size of the merged update; m4 and m16 test it.
- The replay behind the table is one text with inputs repeated, four heads.
- I ran no code and wrote nothing.

Sources:
- [When Dynamic Scaling Fails: A Scale-State Feedback Governs Recurrent-State Quantization (arXiv 2610.15139)](https://arxiv.org/abs/2610.15139)
- [Low-Discrepancy Dither for Quantized Recurrent State Caches (arXiv 2609.39185)](https://arxiv.org/abs/2609.39185)
- [Quantizing Recurrent Language Models Is Easier Than You Think (arXiv 2611.01864)](https://arxiv.org/pdf/2611.01864) (search result only, not opened)

```review
direction: {next: "On the CPU harness longrun239.py add a block-merge arm (round the state every 8th write, the 8-write queue merged at once; also 4 and 16), a frozen or reference-tied scale arm (2610.15139's fix), and a print of the row/column scales over the writes; use recorded writes of at least 8 real texts and include the 98 dear third-quarter heads. Let step 240 finish as the test bed for any price.", why: "Step 239 shows the low-bit state settles at a noise level above its own signal (read error over true read 1.6 to 2.0 at 2 to 4 bit, worse than deleting the head), made by rounding at every write and not by the error at the cut. A price can only route around that level; rounding less often can lower it at the same bytes, and it is a derived handling of state lowering with no added forgetting, as the user asked.", evidence: "longrun239.log (L0h17 state error 0.44 / 18.0 / 10.2 / 5.2 and read error .04 / 1.99 / 1.81 / 1.64 at 6 / 4 / 3 / 2 bit); heads239a (rounding once .0006 vs every write .23); step 239 r3402-r3409 (9.8 / 419 / 138 / 53 nats; layer 0 = 85 % of uniform 4-bit damage); step 225 r3310 (98 heads: 3 bit -36.5, 4 bit -24.5); step 236b r3394-r3401 (X loses 23-29 % at 8 MB and the .50 end state); step 214 (no lead at .60 over mean-5); c171/mine.md (price forecast 626 -> 420, +4 points); arXiv 2610.15139 abstract", test: "CPU: relative read error at tokens 1,024-4,096, deployed write vs merge-every-8 vs frozen scale, at 4 and 3 bit, same bytes; then GPU paired replay of step 239's cells with the winning rule", cost: "CPU about 10 minutes plus one short recording run; then about 5 GPU-h for the step 239 cells, 0.7 GPU-h for the fork of the 98 heads at 3 bit, about 3 GPU-h for N8 .60 two seeds", decide: "if merge-every-8 cuts the read error 3x or more at 3 and 4 bit and beats the frozen-scale arm then rerun step 239's cells and the 98-head fork with it and test X + rule at N8 .60; if the frozen scale does as well then adopt it in all arms as published and keep the level price as the candidate; otherwise build the closed-loop level price alone and judge it on step 240's held-out rows"}
blockers: []
```
