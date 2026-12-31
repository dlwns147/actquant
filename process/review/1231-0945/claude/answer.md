# Research review 1231-0945 (blind reviewer: claude)

## Recommendation

**Freeze the state-head score at the stored-path price and settle it in answers with one new arm on Qwen's counters, and check the Falcon-H1R whole-text pass against the model before reading any more Falcon-H1R numbers.** Stop building further forms of the price until both are read.

The stored-path price (SP) is the state-head score that replays each head's own stored rounding. It now beats GGA+PW's published head cost in KL on three of four hybrids. No answer result supports it anywhere, and the answer tests bought so far cannot show it.

**Why Qwen's counters, and why one arm.** The arm is W: Qwen's current queue G with state heads chosen by GGA+PW's own cost, at the same bytes, schedule and KV cuts.
- **Power:** paired lines on the 100 new counter texts give intervals of about ±1 point (Q − G +0.05 [−0.99, 1.09], r4072). Puzzle answers give about ±8 (Nemotron J − P4 −0.5 [−9.3, 7.8], r4216).
- **Range:** head order matters there. Shuffled state heads cost 20 to 39 points (RESEARCH.md, step 269), and the uncompressed model leads G by 3.8 [1.3, 6.7] on lines both wrote.
- **Cost:** G and the uncompressed row are on file for those texts, so only W is new. My estimate is 1 to 2 GPU-h.
- **Not on file:** W exists only as KL on 8 puzzle texts (W / G 1.323 at 4K, 1.109 at 8K, r4252). I found no answer run of it; the "GGA price" in older Qwen checks was an older price of ours (log 06:32).

**What each outcome changes.**

| W − G on right lines | Next |
|---|---|
| ≤ −1.5, interval below 0 | First answer evidence for the score. Add W to KOR logic and the main tasks, then Falcon-H1R. |
| Within ±1.5, holding 0 | A head order 10 to 30 % better in KL is worth under about a point of content where order matters most. Report the queue as the answer lever and the price as its fidelity part. Move to the KV share on Qwen (2/3 of G's KL, r4095) and the low-bit Mamba-2 state. |
| ≥ +1.5, interval above 0 | KL on given texts is not a sufficient verdict for head choice. Find why before any further KL-only score work. |

**The Falcon-H1R check comes first because r4323 has ended and is not yet in the log.** It says the following (runs/r4323/log.txt):
- The model's own three paths agree to about 1e-8 nats a token: whole text, cached prompt then one pass, and token by token (lines 7–8).
- The project's patched whole-text pass with no error injected is 6.8 to 7.0 nats a token from the model on cnt|28 and 10.3 to 11.7 on maths 543 (lines 11–14). The two modes give identical numbers, so nothing was injected.
- That pass is the reference of steps 324 and 325 (hy324h.py:22–37, 72).
- The price pass builds its scan the same way (hy323p.py:115–124). The attention patch differs between the two files, so I cannot tell whether the prices share the fault.

What follows from it:
- **Void until re-measured:** "price 3 to 20 × too high on Falcon-H1R", the injection ratios, "closed equals open" and "price right in layers 0 to 4".
- **Provisional:** "the score carries" (SP / G2 .624, r4284) and the running answers of step 326. Their KL and answers come from the true step path and engine (engine against the transformers forward 4e-4, r4292 line 12). But the SP, old-price and GGA-cost plans, and the fixed GGA+PW states of the PM-KVQ rivals, come from prices of a pass not shown to be the model.
- **Not established by me:** that the fault is in the scan, or that Tiny-R and Nemotron are affected. On Tiny-R, injection matched the measured codec row (r4293), which suggests it works there.

## Against continuing, and the strongest alternative

**Continuing step 326 (Falcon-H1R answers) as the deciding test.** Keep it running, but expect a tie. On Nemotron, PM-KVQ on a 4-bit GGA+PW state (P4) had twice our KL and answered level with us. The KOR half has little power: 84 of 100 answers end before the first cut (log 07:38). A tie there will say nothing about the score.

**Continuing the price-level line (steps 324, 325).** Its premise is now in doubt. The order test already showed that level is no gate for head order. What level does set is the state-against-KV rate. Measure that directly with KV price × 4 and × 1/4 arms on Falcon-H1R, as was done on Nemotron and Tiny-R; r4284 has no such arms.

**Strongest alternative nobody has measured: a queue from measured damage (owed 25, 28).** The cheapest observation is on Tiny-R, the one model where SP loses (SP / G2 1.100 [.998, 1.303], r4276). Take about 50 heads that SP and GGA order most differently, from the same lowered prefix at .60, and measure each marginal cut. That is about 0.5 GPU-h by my estimate. It tells "no room there" from "SP wrong there". I rank it second because it refines KL, which has not yet been shown to move answers.

## Progress

**Six hours (03:45 to 09:45).** The last choice was carried out in full and produced the first real result on contribution 1.

| Step | Runs | Result |
|---|---|---|
| Blocker B1 fixed | r4144–r4151 | State cuts now at the last fold; 0 plans over the cap. |
| One queue on other hybrids, KL against PM-KVQ on GGA+PW | r4150, r4174, r4197, r4179 | Nemotron .189 (4K .50), .441 (4K .60), .089 (8K .50); Tiny-R .295 (4K .60). The frozen bar of .90 is met with wide margin. |
| Why the old price tied GGA's | r4168, r4202, r4211 | The Nemotron port priced the exact state's error. Replaying the store's own error gives rank .995 and 95 % of heads within × 2. |
| Head choice against GGA's cost, real queues | r4250, r4258, r4252, r4276, r4284 | Nemotron .779 / .893 / .881; Qwen 1 / 1.323 and 1 / 1.109; Tiny-R 1.10 (fails); Falcon-H1R .624 (provisional). |
| Rotated state basis | r4157, r4175, r4276, r4284 | Nemotron .435 / .349 / .576; Qwen 2.2 × worse; Tiny-R 1.41; Falcon-H1R .99. Published and not general. |
| Answers on Nemotron | r4216, r4262 | No room: uncompressed 39.2, ours 37.3, P4 37.7. Large puzzles: uncompressed 3.9 %. Closed. |
| Engine | r4253, r4292 | 2.5 to 3 × faster on Nemotron (1,460 to 2,471 tok/s); Falcon engine passes parity. |

The log also records at 06:25 that Qwen's price was already the stored-path one. SP is therefore a repair of the port, and r4252 is the first comparison of our Qwen price with GGA's real cost.

**Three days.** 12-28 and 12-29 built the queue and showed that gradual lowering beats fixed plans by 22 to 56 points. 12-30 closed the search over orders and found the fold-once write rule, which now holds on all four hybrids. 12-31 opened other families and found the stored-path price.

**What the last direction left open.** Contribution 2 has no general gain: the rotation helps one family and hurts two. The score has no answer evidence on any model.

**Root cause of the stall: the answer tests cannot see the lever being optimized.** Reach and schedule move answers by tens of points. Head order against GGA's moves KL by 10 to 38 %, and its effect on answers is unmeasured. Three new answer settings were bought tonight, all puzzle-type with ±8 intervals and outcomes set by where texts end. The ideas were good; the instrument was wrong for this question.

## Records missed, work bought twice, GPU time

- **Falcon-H1R level work inside an unchecked pass.** r4275, r4288–r4291, r4305–r4308 and r4310–r4315 come to about 6 to 8 card-hours by the log's run budgets (my estimate), plus the lead's attention from 08:10 to 09:40. It could happen because the pass takes its own zero-error run as reference, so a broken pass is invisible. One change: every pass that replaces a model function prints its zero-error KL against the model's own forward on each text and stops above 1e-3. The engine test already does this.
- **Nemotron large puzzles.** Seven arms cost about 6 to 7 card-hours (estimate) and were closed by an uncompressed score of 3.9 %. The uncompressed arm alone would have closed it. Step 326 repeats the pattern: our arms started two minutes after the room arms. One change: compressed arms start after the room line is read.
- **Falcon-H1R price pass.** About 3 card-hours (estimate) ran at 1,790 s a text before the rewrite to 283 s (log 07:42). Since corrected.
- **Relaunches from memory and name faults.** r4135, r4192–r4201, r4160–r4167 in part, r4186, r4187, r4226, r4279, r4280 and r4271 cost minutes each. The cause is the one named in the last review: no one-row run at real length before an array.
- **Nearest prior work (owed 22).** QBitDelta's page shows me the title only as well; a search summary describes per-head bit allocation by output effect on Gated DeltaNet. It bears on the word "ours", not on the next test.
- **GPU use.** gpu_use.txt shows 134 card-hours in 24 h at 59 % mean utilization, 30 % slow, with 127 runs unseen. The pairing of runs and the new engine answer the user's 06:18 word in part.

## Uncertainties

- My reading of r4323 rests on the code: with no heads switched on, the patched pass adds nothing. Two texts, one model.
- Whether W moves counter lines is unknown. The earlier codec change cut KL to about .7 and gave +1.3 [−0.3, 2.9] on common lines, so a tie is the likelier outcome. A tie is still a result.
- I ran no code and wrote nothing.

Sources: [QBitDelta, Research Square rs-12098009](https://www.researchsquare.com/article/rs-12098009/v1)

```review
direction: {next: "Freeze the state-head score at the stored-path price. Run one new answer arm on Qwen3.5-4B counters: W = queue G with state heads chosen by GGA+PW's own cost, same bytes, schedule and KV cuts, on the 100 new counter texts at .50. Before reading any further Falcon-H1R number, check the price pass and the patched whole-text pass at zero error against the model's own forward. No new price forms until both are read.", why: "The stored-path price beats GGA's head cost in KL on three of four hybrids, but no answer shows it, and puzzle answers cannot: their intervals are about 8 points and a rival with twice the KL tied on Nemotron. Counter lines give about 1 point, head order is known to matter there, and G and the uncompressed rows are on file. r4323 shows the Falcon-H1R patched pass is not the model.", evidence: "r4252 W/G 1.323, 1.109 (Qwen, KL only); r4250, r4258 S2/G2 .779, .893, .881 (Nemotron); r4276 SP/G2 1.100 [.998, 1.303] (Tiny-R); r4284 SP/G2 .624 (Falcon-H1R, prices unverified); r4216 J - P4 -0.5 [-9.3, 7.8]; r4072 Q - G +0.05 [-0.99, 1.09], uncompressed - G +3.8 [1.3, 6.7] on common lines; runs/r4323/log.txt lines 7-8 and 11-14", test: "W against G on right lines of the 100 new counter texts at .50, paired by text", cost: "1 to 2 GPU-h for W (estimate); minutes for the parity check; about 1.3 GPU-h to retake Falcon-H1R prices if the price pass shares the fault", decide: "if W - G <= -1.5 points with the interval below 0 then the score is shown in answers: add W to KOR logic and the main tasks, then Falcon-H1R; if W - G >= +1.5 with the interval above 0 then KL on given texts is not a sufficient verdict for head choice: find why before further KL-only score work; otherwise head order at this scale is worth under about a point: report the queue as the answer lever and the price as its fidelity part, stop score variants, and move to the KV share on Qwen and the low-bit Mamba-2 state"}
blockers:
  - {claim: "Falcon-H1R readings of steps 324 and 325, and possibly the prices behind the running step 326 plans (SP, J, G2 and the GGA+PW states of P4 to P6), come from a whole-text pass that is not the model, so 'price level too high', 'the score carries' and the step 326 comparisons cannot be read as they stand", evidence: "runs/r4323/log.txt lines 7-8: the model's own three paths agree to about 1e-8 nats a token; lines 11-14: the patched pass with no error injected is 6.8 to 7.0 and 10.3 to 11.7 nats a token from the model, modes cap and inj identical; hy324h.py:22-37 and hy323p.py:115-124 build the scan the same way", fix: "Run the zero-error pass of hy323p (price mode) and of patch2 against the model's own forward on the two texts, with Tiny-R and Nemotron as controls. If the price pass is off, retake the Falcon-H1R prices, rebuild the plans and rerun the affected arms of steps 323 Q and 326. Withdraw the level statements either way."}
```
