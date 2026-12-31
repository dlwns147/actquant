# Research review 0101-0345 (blind reviewer: claude)

## Recommendation

**Measure where the answers are lost before any further test of the score or the code: run four reference rows on the 8K main items, with nothing cut.** Every arm in the main table, ours and the rivals', shares the same start (W4 weights, 8-bit nearest state stored at every write, 4-bit KV). No row shows what that start costs on these items.

The four rows, each 200 items x 2 seeds at 8K with no cap and no cuts, read as not-ended %, tokens, and right % for maths and puzzles apart:

| Row | State | KV | What it isolates |
|---|---|---|---|
| R0 | exact | exact | the W4 model itself (the row "asked of the user, unanswered", `facts376.md:13`) |
| R1 | 8 bit, nearest, PW, every write | exact | the state start code |
| R2 | exact | 4 bit | the KV start code |
| R3 | 8 bit, stochastic rounding | exact | the published cure for state-rounding length growth |

**Why this is the strongest move now**

- **The largest loss in the table is not the one the project is working on.** At 8K .60 no text is stopped by full memory, yet 31.5 % of Op's texts and 32.2 % of the 5-bit form's do not end. In maths it is 50.5 % and 47.8 % (`read376_60u.txt`). Right-among-ended is 96 to 97 % in every arm.
- **A record on file says the uncompressed model ends far more.** The 12-28 11:44 log entry (`log.md:4845`) gives the BF16 original at N8 ending 92.2 % (maths 73.5, puzzles 95.6), on other items. It also says W4 alone lengthens maths (unfinished 65 against 55 %, r200), and "whether 8-bit state or W4 does it needs the W4 reference row". That row was never run.
- **Published work names the suspect.** I opened "Lost in Rounding" (arXiv 2611.12127). It reports that nearest rounding of a BF16 state makes hybrid reasoning models think longer. On Qwen3.5-9B cap hits rise from 118 to 223 and accuracy falls from 85.6 to 70.8 %. It attributes this mostly to rounding bias, and stochastic rounding at the same width removes it. Our arms round to 8 bit, not 16.
- **The state code moves maths endings by about 10 points, in both directions.** At 8K .60, X minus Op is -9.3 [-15.8, -2.9] on maths and +6.9 [1.7, 12.1] on puzzles (r4976). The 5-bit form ends 95 of 182 maths texts against 70 to 76 for every other arm, cause unknown (`maths379.txt`). No ordering effect on file is that large.
- **KL on given texts cannot see this.** Rounding on Qwen was judged by teacher-forced KL (step 373) and contribution 2 was then closed (i29, 03:04). KL measures fidelity on a fixed text, not whether free generation runs longer.

**What each outcome changes**

- **R0 ends many more maths texts than R1 (10 points or more):** the state start code is the largest loss at .60 and every rival carries it. Contribution 2 reopens with a real target: a state code for falling widths judged by the uncompressed model's own length, with R3 as the published rival. Contribution 1's price would also need a term that KL does not give.
- **R0, R1 and R2 all end far more than the .60 arms:** the loss is made by the cuts. Then order and timing have room at .60, and the score has a cell where it can be judged.
- **R0 itself leaves about 30 % not ended:** the loss is W4 or the items. The .60, .70 and .80 cells cannot separate any two methods; stop them. Answers for the score then come only from reach at .50, KOR logic and the counters, and the user is asked about the regime.

**Cost.** About 3 to 4 GPU-h, one card each, read within about two hours (my estimate from the 0.7 to 0.9 GPU-h cells of step 376).

**Does it need the user?** The wait is recorded as the researcher's own ("the W4 reference row waits for the user's word", `log.md:4848`). I found no user word against it in what I read. Reference rows were run without asking on the counters, KOR logic and Falcon-H1R. I would tell the user and run it as a diagnostic told beside the table.

**Against continuing as queued.** Step 383 (our queue with GGA's head order, 8K and 16K .50) is on cards and should finish. Its likely reading is "not shown":

- Inside the 5-bit form's length limit even arms with a fifth more memory gain only -3.2 to +6.8 (`room50.txt`).
- Our head order and GGA's give KL 1.001 and answers +0.41 on the Qwen counters.
- The i29 decision already names what follows a null: "where is there a hybrid and a long-output task with room". The four rows answer that for the main tasks at once.

Do not raise the Falcon-H1R draws (15 GPU-h for an effect expected under 3 points). Keep the user-ordered .70 cells on Slurm at low priority.

**Strongest alternative nobody has measured.** Lowering the floor, which is the only lever that moved answers by more than 10 points (reach). Our "2-bit" state costs 4.45 bit a value with scale and queue, and the exact window is 256 tokens against KIVI's 128 (`RESEARCH.md` Queue, 12-28). The cheapest observation needs no GPU: the tokens of reach a MB at 8K and 16K .50, times the finishing hazard already computed on 12-28 (352 more tokens gave 2.2 to 5.9 points). It does not change the recommendation, because the four rows bound every cell and the floor needs the user's word on the menu.

## Progress

**Six hours (21:45 to 03:46)**

The last choice (D1 D3 D2) was carried out in full and most of it came back negative.

| Line | Result | Runs |
|---|---|---|
| Counters, allocation alone | Our cuts on the rivals' plain code lead all four PM-KVQ forms at .50 (+3.3 to +7.8 lines). Not shown at .60 (+0.5, +1.6, +1.1 against three of four). The recall-slip reading at .50 rests on one text. | r4866, r4869, r4928 |
| Main table, allocation alone | Op leads every PM-KVQ form at .50 (4K +13.2 to +38.2, 8K +7.5 to +20.5). Against the 5-bit form the lead is reach only: inside its limit -0.2 at 4K and +0.8 at 8K. No lead over the 5-bit form at .60. | r4970, r4972, r4974, r4976 |
| Our state code | X minus Op holds 0 in all four cells, pooled +0.44 [-2.31, 3.12]. Dither, read-shaped rounding and write correction left the method. | step 376 |
| Rounding on Qwen | Nearest is best in KL at every width; stochastic is 1.1 to 26 times worse. The opposite of Falcon-H1R. | r4947 |
| Rounding predictor | Passed its frozen rule (9 of 11 cells), but always-nearest is right in 11 of 11. Closed. | r5073, i29 |
| Head order on Falcon-H1R | KL .835 [.772, .963] at equal counts, resting on three of eight texts. Coupled answers +0.5 [-5.0, 6.0], not decided. | r4925, r4985 |
| Rivals rebuilt | PM-KVQ with its integer program changes no verdict. 2611.38968 with its own state code collapses to 0.0 to 0.2 right (run without its error feedback, by the user's word). | r4939, r4964, r5000 |
| Engine | State cuts 155 to 32 ms an event, steps 1.185 times faster, byte parity. | r5069 |

**Three days.** 12-28 to 12-30 built the queue, closed the search over orders (step 294: none of 42 queues 3 % below X) and found fold-once-in-9. 12-31 took the price to other hybrids and found the state store's build-up. 01-01 stripped the method to its price and queue on the rivals' code, and found the lead is reach.

**What the last direction left open**

- Whether anything in the method beyond "the state may be lowered too" earns answers.
- Why about a third of texts do not end at .60 in every arm.
- Whether a state code can change answers other than through length.

**Root cause of the stall.** The choice of where to look, not a shortage of ideas. The project has tested "does a better order or code give answers" at least six times in cells whose room was unmeasured or already known to be small:

- step 294 (orders);
- step 298b (.989 of X);
- step 336 (all cuts cost +0.48 lines on counters);
- r4334 (head order +0.41);
- steps 372 and 376;
- now step 383.

Each returned "not shown". Meanwhile the one loss large enough to matter, texts that do not conclude, was set aside as "length" and never traced to its source.

## Records missed, work bought twice, GPU time

- **The 12-28 note on where points can be won (`log.md:4845`) was written and not applied.** It names the reference row that would split W4 from the 8-bit state. The row then waited four days for a person while the main table was built three times around it.
  - Why it could happen: an answers test can be queued without a measured room for its cell.
  - One change: a cell enters `plan.md` for an answers test only with its room on file (uncompressed minus the best arm, inside reach); a cell with room below the bar is closed.
- **The last review's length readout (D2) was put behind a KL gate.** The choice said it "comes only after a rounding wins on Qwen", and winning was judged by KL. The same cause and the same change as above.
- **GPU use** (`gpu_use.txt`): 42.4 of 175.3 gs14 card-hours counted lost in 24 h. In this window the item is `k371.sh` (2.3 of 9.2), the one-by-one state cuts, repaired by step 381. Nothing else of consequence.

## Uncertainties

- The 73.5 % maths figure is BF16 weights on other items, and counts "ended" only. The true gap on the present items may be much smaller; that is what R0 measures.
- The published length effect is for a 16-bit state. Stochastic rounding is far worse than nearest in KL on Qwen at low widths, so R3 may fail at 8 bit.
- The user said on 12-29 that gains from making texts end are not allocation. Restoring the uncompressed model's own length is a different thing, but that reading is mine and should be put to the user with the rows.
- The budget was raised from 1,600 to 1,700 GPU-h at 01:13 by the researcher. I found no user word for it; the charter lists budget changes as a blocking checkpoint.
- I read only the abstract page of 2611.12127. I ran no code and wrote nothing.

Sources: [Lost in Rounding, arXiv 2611.12127](https://arxiv.org/abs/2611.12127)

```review
direction: {next: "Run four reference rows on the 8K main items with nothing cut (W4, 200 items x 2 seeds): R0 exact state and KV; R1 state 8 bit nearest + PW at every write, KV exact; R2 state exact, KV 4 bit; R3 as R1 with stochastic rounding. Read not-ended %, tokens and right %, maths and puzzles apart. Let step 383 finish beside it; do not raise the Falcon-H1R draws; keep .70 cells on Slurm at low priority.", why: "At .60 no text is stopped by memory, yet about a third of texts (half of maths) do not end in every arm, ours and rivals alike, and ended texts are 96 to 97 % right. A 12-28 record says the uncompressed model ends far more and names this row; published work reports nearest rounding of the state lengthens Qwen3.5 reasoning. Order and code tests keep returning 'not shown' because the room of their cells was never measured.", evidence: "read376_60u.txt (Op not ended 31.5, maths 50.5; 5-bit form 32.2, 47.8; full memory 0.0); log.md:4845 (BF16 N8 ends 92.2, maths 73.5; W4 unfinished 65 vs 55, r200); facts376.md:13 (no uncompressed row); r4976 X - Op maths -9.3 [-15.8, -2.9], puzzles +6.9 [1.7, 12.1]; maths379.txt (5-bit form ends 95 of 182, others 70 to 76); room50.txt; r4947; r5073; r4985 +0.5 [-5.0, 6.0]; arXiv 2611.12127", test: "R0 against R1, R2, R3 and the .60 arms on file: paired not-ended % in maths at 8K", cost: "about 3 to 4 GPU-h, four cards, about two hours (reviewer's estimate)", decide: "if R0 ends at least 10 points more maths than R1 then the state start code is the main loss: reopen contribution 2 against the uncompressed length with R3 as rival; if R0, R1, R2 all end far more than the .60 arms then the cuts make the loss and the score is judged at .60; otherwise (R0 itself about 30 % not ended) stop the .60, .70, .80 cells, judge the score by reach at .50, KOR logic and counters, and ask the user about the regime and the floor"}
blockers: []
```
