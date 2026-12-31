# Research review 1231-1545 (blind reviewer: claude)

## Recommendation

**Continue the course started at 15:35 and make it the main line: find what in the 8-bit state store makes the KL on Falcon-H1R-7B, repair it at equal bytes, and carry the repair to the other three hybrids before any further score, search or head-choice answers work.** This is contribution 2 (a state quantization method for hybrids in general), and it is now the largest measured lever on file.

**Why this and not the score.** Today's tests closed the score question from both sides and opened the store question:

| Part of our queue | What today showed | Source |
|---|---|---|
| Head score (stored-path price, SP) | A queue ordered by measured one-cut KL gives .980 [.915, 1.019] of SP's KL; SP is at the ceiling of single-cut prices. | step 333, r4386 |
| KV price | Rank .994 to .997 against measured cuts; a queue on measured prices has the same order. | step 337, r4383 |
| Head choice in answers | W − G +0.41 [−0.50, 1.32] on Qwen counters; SP − G2 −5.5 [−13.8, 2.8] on H1R puzzles, where a 3-point effect needs about 22 seeds a side. | r4334, r4369, r4377 |
| All cuts together | 29 % of the queue's KL on H1R; +1.63 [0.73, 2.50] right lines on 200 Qwen counter texts. | read338.txt, p173 |
| Starting codes, nothing cut | 71 % of the queue's KL on H1R (79 % without the counters); the 8-bit state alone is 95 % of that. | read338.txt, read341.txt |

On the six natural H1R texts, the 8-bit state with nothing cut costs 19 to 353 nats over about 8K tokens. KV at 8 bit costs 1.6 to 8.6 on the same texts, so the state store is 12 to 41 times worse (read341.txt, rows E8 and Z8). Lowering every state head from 8 bit onward adds less than the 8-bit store itself. An error that does not shrink with bits is not rounding of the matrix; it points to the format.

**The test is already running and is the right one.** Step 345 (r4433 to r4440, mk345.py) is a 2 × 2 of matrix codes against the eight waiting writes, which are kept in FP8 (up to 6 % off a value at any matrix width). It adds an INT8 write format at the same bytes in the real queue. I have no blocker against it.

**What each outcome changes.**

| Step 345 reads | Next |
|---|---|
| Writes carry it (Qo / E8 ≥ .5) and INT8 repairs the queue (SPi / SP ≤ .90, interval below 1) | Run the prior check. Run the same four arms on Nemotron, Tiny-R and Qwen (KL, 8 texts each). Give the rivals the same write format as an arm, so the gain is credited to the codec. Retake the 6-bit price level once. |
| Matrix codes carry it (E8w / E8 ≥ .5) | One KL run with the matrix at 12 and 16 bit under the same scale rule, and at 8 bit with a scale that clips nothing. If 16 bit does not remove it, the scale rule or clipping is the cause; Q-Mamba reports outlier states and channels on Mamba-2 and uses separate scales. If it does, ask the user whether the state may start above 8 bit while the cap is not full. |
| Neither or both | 8-bit state rounded at every write against fold once in 9. The fold gate of step 322 (a) was read at 6 and 4 bit only. |

**Answers readout.** Use Qwen counters only, and only if Qwen shares the cause; step 344 (r4428 to r4432) is measuring the starting codes there. On H1R puzzles no arm is below the uncompressed model beyond sampling (SP 71.6, G2 77.1, four uncompressed samples 70.6 to 78.9), so a codec gain cannot show there.

**Against the strongest alternative nobody has measured.** That is owed 25: prices of cuts taken from an already lowered prefix, reopened by p173. Its prize is bounded by what all cuts cost (29 % of KL on H1R, about 1.6 lines on Qwen counters), and 80 real queues on Qwen found no better order (step 294). The cheapest observation is about 50 disputed cuts from one lowered prefix on H1R, 0.5 to 1 GPU-h. I would not buy it before the store is repaired, because the repair changes the base every such price is taken from.

**What to stop.** No more answers tests of head choice, including the shared-prefix fork (owed 33), until a setting has a measured loss to recover. No new price forms.

## Progress

**Six hours (09:45 to 15:45).** The last choice (D1 D2 D3) was carried out in full and both of its tests were read.

- **Falcon-H1R on clean prices:** SP / G2 .709 [.645, .746], 8 of 8 texts, and against PM-KVQ on GGA+PW .53 to .65 (r4340). The price level holds at 6, 4 and 3 bit (r4335). The "3 to 20 × too high" finding was the wrong forward pass alone.
- **Head choice in answers on Qwen counters:** a tie, and KL ties there too (1.001 [.905, 1.135], r4351). KL was not a wrong verdict.
- **Head choice against width mix:** both carry; head choice alone is .904 [.857, .988] at our counts and .818 at GGA's (step 334, r4361).
- **Present method against settled rivals on counters:** G 48.0 against the best rival 43.2, +4.9 [2.2, 7.4] (r4404). The write rule differs, so this is not credited to allocation alone.
- **Tiny-R:** a tie on the tasks it was priced on (1.008), a loss on counters outside its calibration (r4276, post hoc).

**Three days.** 12-28 and 12-29 built the one queue and showed gradual lowering beats fixed plans. 12-30 closed the search over orders and found the fold-once write rule. 12-31 took the method to three other hybrids, found the stored-path price, proved it is at its ceiling, and found the store's error at the top of the menu.

**What the last direction left open.** The score has no answer evidence on any model, and today shows why: at the .50 cap the whole method sits within about 2 lines of exact on Qwen counters (+2.06 [0.43, 3.67], r4413) and within sampling on H1R puzzles.

**Root cause of the stall.** Every KL table on the Mamba-2 hybrids since 02:4x compared arms that all carried the same starting codes, and no table held the uncut row. Two thirds of the KL was therefore invisible for about twelve hours while work went into the 29 % that cuts make. The first exact-against-uncut row on a hybrid is step 338 at 14:49.

This answers the user's question of 05:06, "그니까 왜 아직도 점수에 기존 방법보다 더나은 방법을 못찾는 거지?": a better score was found in KL, it is at its ceiling, and what remains is not in the score.

## Records missed, work bought twice, GPU time

- **The uncut row was never a standing arm.** The notebook recorded on 12-27 00:20 that the kernel reads its write queue after FP8 rounding (1.5 % of the readout), and it was never priced as a cost. One change: every queue table carries the uncut row (state 8 bit, KV 4 bit) beside exact, so the start's share is always on the page.
- **H1R answers bought without power.** Room arms, SP and G2, and three more uncompressed samples (r4352 to r4354, r4369, r4370, r4376 to r4379) were budgeted at about 9 GPU-h. They ended at "22 seeds a side". The ±8 interval on 102 Nemotron puzzles (r4216) and the researcher's own 09:52 choice text already said so. It could happen because the room gate is a point rule (≥ 3) with no interval. One change: two uncompressed samples first, and compressed arms only if their flip rate is below the effect sought.
- **Verdict frozen on one set.** Step 336's "cuts under 1.9" (14:16) was corrected at 14:59 by p173 from step 305b, which was on file; round i25 was asked on the wrong premise. The pooled read (pool343.py) now exists; keep it in the read script.
- **Step 331 redone as step 334** (about 2.8 GPU-h budgeted): the arms mixed the price with the hand-out rule, caught by p170. The reading stood in kind.
- **09:57 host memory:** eight price passes at 35 GB each filled gs14; five parts were rerun, minutes lost, rule set.
- **GPU use.** gpu_use.txt shows 160 gs14 card-hours in 24 h at 65 % mean utilization, 25 % slow, with no slow spell listed after 09:03; 146 runs were not seen. The 15:45 measurement answers the user's 15:43 question: one Python thread, 361 s of prompt reading at 0 % GPU per arm, and cuts row by row (4.45 steps a second against 14.6). The cure (step 346, prompt cache and batched cuts) is being built.

## Uncertainties

- Step 345 may be read before this review is. My forecast is that the waiting writes carry it; that is a forecast.
- The store finding is KL on 8 given texts of one model. The two counter texts behave the other way (start share .076).
- Qwen's share (.264) used another reference (p173); a cause shared across models is not shown.
- I did not check whether the prices already include the write error.
- For Q-Mamba I opened the abstract page only; Quamba2 I know from the search summary only.
- I ran no code and wrote nothing.

Sources: [Q-Mamba, ACL Findings 2025](https://aclanthology.org/2025.findings-acl.551/), [Quamba2, arXiv 2503.22879](https://arxiv.org/abs/2503.22879v3)

```review
direction: {next: "Make the 8-bit state store the main line: read step 345 (waiting writes in FP8 against matrix codes, INT8 writes at equal bytes), repair the part that carries the KL, then run the same arms on Nemotron, Tiny-R and Qwen. No further score, search or head-choice answers work until then.", why: "The score is at the ceiling of single-cut prices and all cuts together make 29 % of the queue's KL on Falcon-H1R; the 8-bit state with nothing cut makes about two thirds, an error that does not shrink with bits. It is the largest measured lever and it is contribution 2.", evidence: "read338.txt: start .708 [.481, .797], state cuts .166, KV cuts .121; read341.txt: state 8 bit .948 [.921, .967] of the start, E8 19 to 353 nats against Z8 1.6 to 8.6 on natural texts; r4386: M2 / SP .980 [.915, 1.019]; r4383: KV price rank .994 to .997; r4334: W - G +0.41 [-0.50, 1.32]; r4369: SP - G2 -5.5 [-13.8, 2.8]; p173: uncut - G +1.63 [0.73, 2.50]; log 12-27 00:20 (FP8 queue, 1.5 % of readout)", test: "Step 345 as frozen in mk345.py: Qo / E8 and E8w / E8 name the part; SPi / SP <= .90 with the interval below 1 names the repair", cost: "Step 345 is running (8 x 0.6 GPU-h budgeted); the same arms on three more models up to about 5 GPU-h each at that budget; a 12 / 16-bit matrix arm about 5 GPU-h if needed", decide: "If the writes carry it and INT8 repairs the queue then prior check, the three other hybrids, the same format for the rivals, and Qwen counters as the answers readout if Qwen shares it; if the matrix codes carry it then 12 and 16 bit and an unclipped scale in one KL run, and ask the user about a start above 8 bit if only more bits remove it; otherwise 8 bit rounded at every write against fold once in 9. Owed 25 waits for the repaired store."}
blockers: []
```
