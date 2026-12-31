# Research review 1231-2145 (blind reviewer: claude)

## Recommendation

**Put the "when does the stored state error build up" test on the cards now, with Qwen first, instead of leaving it second behind step 369 and about fifty main-table reruns.** Read it in answers through output length and ended texts, not through KL alone.

This is the test already on file as owed 53 (from `ideas/i27/claude/answer.md`). I would widen it in two ways:

- **Add the fold period as an arm.** Rounding at every write against once in 9 is still a hand-set choice (user 20:35: "이건 뭐에 맞춰서 하는게 맞지?"). The same error recursion should predict it, so one grid can answer both the rounding and the fold question by measurement.
- **Add a length readout on Qwen.** Run arm X with the rounding the rule picks against X as it is, and read ended %, paired length of ended texts, and right %.

**Why this is the strongest line now**

- **It is the first mechanism this week with a large measured size.** On Falcon-H1R the 8-bit matrix code makes most of the queue's KL, and it does so by build-up through the recursion. Coding the exact state fresh leaves −.001 of the KL above the floor, and stochastic rounding leaves .031 (r4495). In the real .50 queue stochastic over nearest is .534 [.482, .591], 8 of 8 texts (r4721).
- **The cure is not general, and that is the opening.** On Nemotron nearest is better at 4 bit (2.24 [1.98, 2.82]) and at 3 bit (1.23) (r4629). The papers the log names report stochastic rounding worse on Qwen-family states at some widths (log 19:13). Uniform stochastic rounding is published; a criterion for which rounding at which head and width is not in the three papers the project read.
- **A derived rule exists and has not been run.** Stored error follows e' = a·e + ρ, so stochastic rounding wins when its extra one-fold energy is smaller than the build-up factor of correlated errors. It has no tuned constant. Step 364's post hoc energies agree in direction on H1R at 8 and 4 bit and are near a tie on Nemotron (log 19:59).
- **Choosing by the stored-path price was only judged where it could not show.** On H1R, per-head choice over stochastic everywhere was 1.054 [.911, 1.165], but stochastic wins at all five widths there (r4622). The choice also agreed between halves of the texts for only 61 to 78 % of heads (r4575), so the price is a noisy chooser. Nemotron and Qwen are where a choice has room.
- **Qwen has no rounding grid at all**, and Qwen is the only model with answer tables that have room.

**Why length is the answer readout**

- In the main table an ended text is 95 to 100 % right, so the score is mostly whether a text ends before memory is full (r4534, `reach361.py`).
- "Lost in Rounding" (2611.12127), which I opened, says in its abstract that rounding the recurrent state makes hybrid models write longer, that this is mostly rounding bias, and that stochastic rounding removes it.
- The project has seen the same thing: with the exact prompt the static row gained +7.5 [1.8, 13.2], almost all from texts that newly ended (r4463, p176's split of 87 gained and 57 lost).
- So a state code that stops the model writing longer should show as more ended texts at .50 and .60. That is the one route I can see from today's KL gains to answers on Qwen.

**Cheapest decisive sequence**

| Step | What | Cost |
|---|---|---|
| 0 | Postdiction on files: compute the rule's sign per head and width from step 364's saved statistics and compare with the held-width results r4622 and r4629. | CPU, minutes |
| 1 | Qwen, whole state held at 8 / 6 / 4 / 3 / 2 bit: nearest against stochastic, at every write and once in 9, 8 texts, with one duplicate arm as noise floor (owed 46). | about 3 to 4 GPU-h |
| 2 | Nemotron and Qwen: the rule per head and width against the best uniform rounding and the published decay-band mask (owed 45), on fresh texts. | about 4 to 6 GPU-h after `hy363` is batched |
| 3 | Qwen answers: X with the chosen rounding against X, 4K and 8K at .50 and .60, 400 rows. | about 4 GPU-h |

These costs are my estimates from the budgets of steps 360, 361 and 363.

**What each outcome changes**

- **The rule beats the best uniform rounding by 10 % or more on Nemotron or Qwen, and the mask too:** it becomes the contribution 2 candidate. Take it into real queues on all three models, then step 3.
- **Qwen shows no rounding effect at any width or fold period:** the lever is specific to Mamba-2 states at high width. Report stochastic rounding as a published part and stop the line. The largest remaining loss at .50 is then the bytes of the lowest setting, which is a question for the user.
- **Step 3 moves length but not right %:** report it as a length effect and do not credit allocation.

**Against continuing as queued.** The present order is step 368 tests, 16K .50 H and A, step 369, 16K .60 X, the B rows, then the G rows (log 21:22). Owed 53 is not built and waits for "hy363 made faster first". Both outcomes of step 369 lead to the same next step (`mk369.py`, decision 21:22), so nothing is gained by waiting for it. The 16K reruns are user-ordered and should go on, but their .50 cells are already known to read as reach (owed 47), so they should not hold the cards ahead of the only open mechanism.

**Strongest alternative nobody has measured.** That is the wall at .50, where the texts that do not end carry the largest answer loss in the table. The log records them only as stopped when memory is full; i27 puts them at 32 to 40 % of texts. No score or codec moves it; only a lower floor does (below 2-bit KV, fewer state bytes at the floor, or dropping tokens), and that question to the user is unanswered in the RESEARCH.md Queue. No GPU observation is worth buying before the user answers. Ask once, with the reach split of step 361 beside it.

## Progress

**Six hours (15:45 to 21:45)**

- **The last choice was carried out and its test read.** Step 345 found the matrix codes carry the loss, not the waiting writes: exact writes on an 8-bit matrix leave .994 of the KL. INT8 writes are worse (1.313), so that branch is closed on H1R (r4440).
- **The cause was then found in three steps.** Step 360 showed build-up through the recursion, step 364 showed correlated errors (shown on Nemotron, post hoc on H1R), and step 363 showed the size in real queues.
- **Our head order still pays on H1R at equal counts:** .775 [.700, .845] against GGA's (r4721). The same ratio under stochastic rounding everywhere is owed (51).
- **Qwen counters:** starting codes and cuts each cost about 1.7 lines of 100 (r4432). G leads all four rivals with the exact prompt at both caps (r4466, r4467), but the write rule differs; step 369 tests that now.
- **The fidelity audit the user ordered found real faults.** The prompt was read on coded KV and its state rounded 51 times on counter prompts. The PM-KVQ port had no integer program, and 2611.38968 ran without its own state code. All Qwen tables are provisional (log 16:43); gates against the originals now exist (r4454, r4455, r4759, r4771).
- **Main table with the exact prompt:** X leads at .50 mostly by reach. At N4 .60 it has no lead over the 5-bit form (−2.0 [−8.9, 4.9], r4536), and at N8 .60 it is shown only over the 4-bit form and the static split (r4723).
- **Engine:** grouped cuts are bit-identical and 2.9 times faster for the whole run on arm X (r4710), and 8.2 to 23.5 steps a second on joint300 (r4453).

**Three days.** 12-28 to 12-30 built the queue, closed the search over orders and found the fold-once rule. 12-31 took the method to other hybrids, put the score at its ceiling, and moved the work to the state code, where the first cause with a large size appeared.

**What the last direction left open**

- Whether any of this holds on Qwen.
- Whether a criterion beats uniform rounding anywhere.
- Whether a KL gain reaches answers; 2611.12127's abstract says the heads ranked highest by teacher-forced KL did not reproduce its length effect.

**Root cause of the stall.** The project has no answer readout on which its own parts can show. The .50 cells measure the bytes of the lowest setting, H1R puzzles have no loss to recover, and counters hold about 3 lines. KL gains of .53 to .78 therefore stay claims on eight given texts. Reading length and ended texts as outcomes of the state code is the cheapest repair.

## Records missed, work bought twice, GPU time

- **Table rebuilt before its rivals were repaired (about 8 GPU-h budgeted).**
  - The 16:43 audit already named the missing integer program and the missing state code of 2611.38968. Step 361 was sent from 17:50 on the record line "no effect at .50 / .60", which `room368.txt` shows wrong in 6 of 24 cells.
  - Bought twice: the N8 .60 rows of A, H and I and the N4 .60 row of A (r4553 to r4558, r4531, r4532), the S rows (r4523, r4524, r4561, r4562), and the loss grid of step 356 (r4473 to r4475), replaced by step 367 three hours later.
  - It could happen because repairs went in one at a time and the launcher does not know an arm's open departures.
  - One change: a main-table row is queued only when every line of that arm's `refs/*/departs.md` is closed or told.
- **Step 346 told as the repair while arm X did not use it.** r4533 to r4538 ran with one-by-one state cuts (905 of 1,669 s, 983 of 2,899 s), about 2 card-hours; the researcher found it at 19:37 after the user asked again. One change: every run prints its cut path and `[t346]` shares in the result line.
- **Slurm cards that CUDA cannot open.** Roughly 90 submissions between r4563 and r4719 failed on n77 to n80, n84, n89 or on missing mounts. Few card-hours were lost, but the step 363 queues were sent at 18:52 and read at 21:15. `kjobhyb.sh` takes an exclude list only when one is passed. One change: a standing bad-node list in `kjob194.sh` and `kjobhyb2.sh`, plus a ten-second mount and CUDA preflight.
- **49 of 64 host cores on a Hadamard matrix** rebuilt at every call (`grid356.py:39`, steps 356 and 367), found when the user asked at 21:0x and repaired.
- **`gpu_use.txt`** shows 53.7 of 169.3 gs14 card-hours lost in 24 h. The largest items (`k322n.sh`, `k322r.sh`, the 317 scripts) are from before this window; in the window `k361.sh` lost 3.5 of 16.1, which is the arm X item above.
- **A verdict frozen on one model:** "stochastic everywhere kept" (21:15) was read on H1R alone and corrected by round i27 seven minutes later; nothing was spent on it.

## Uncertainties

- I did not check which rounding the Qwen state code of arm X uses today. The records mention an earlier dither engine (E-0170) and step 210, so the Qwen grid may be partly on file.
- The rule's agreement with step 364 is post hoc, on two texts a model, in state energy rather than KL.
- The length route rests on one paper's abstract and one static row; it may not hold under a falling width.
- `room368.txt` covers the main-table classes only. If the counter texts behave like the 16K class, the .60 rivals of step 369 change with the integer program and only its .50 verdict is final. A CPU run of `room368.py` on the counter specs settles this.
- I opened the abstracts of 2611.12127 and 2611.01864 only; the other papers are as the log reports them.
- I ran no code and wrote nothing.

Sources: [Lost in Rounding, arXiv 2611.12127](https://arxiv.org/abs/2611.12127), [Quantizing Recurrent Language Models Is Easier Than You Think, arXiv 2611.01864](https://arxiv.org/abs/2611.01864)

```review
direction: {next: "Run the stored-error build-up test now, Qwen first: whole state held at 8/6/4/3/2 bit, nearest against stochastic rounding, at every write and once in 9; then the derived rule per head and width (e' = a e + rho) against the best uniform rounding and the published decay-band mask on Nemotron and Qwen; then arm X with the chosen rounding against X on Qwen 4K and 8K at .50 and .60, read as ended %, paired length and right %. User-ordered rival rebuilds go on beside it; the 16K reruns do not go ahead of it.", why: "Build-up of the state's rounding error is the first cause this week with a large measured size, its published cure flips sign by model and width, a rule with no tuned constant is on file and unrun, and Qwen has no rounding grid. Output length is the one readout where a state code can reach answers: ended texts are 95 to 100 % right and published work ties state rounding bias to longer output.", evidence: "r4440 exact writes .994, INT8 writes 1.313; r4495 fresh -.001, stochastic .031, 56 of 1,056 heads hold 90 %; r4622 H1R stochastic better at all five widths; r4629 Nemotron 4 bit 2.24 [1.98, 2.82], 3 bit 1.23; r4721 SS/SP .534 [.482, .591], SB/SS 1.054, SC/GC .775; r4575 choice agrees between halves 61 to 78 %; log 19:59 step 364 energies; r4463 static +7.5 [1.8, 13.2] by newly ended texts; r4536 X - 5-bit form -2.0 [-8.9, 4.9]; ideas/i27/claude/answer.md; arXiv 2611.12127 abstract", test: "Step 0 on files: the rule's sign from step 364 statistics against r4622 and r4629. Step 1: Qwen held-width grid, 8 texts, with a duplicate arm. Step 2: rule / min(nearest, stochastic) on fresh texts, Nemotron 4 and 3 bit and Qwen. Step 3: X with the chosen rounding against X, 400 rows a cell.", cost: "step 0 CPU minutes; step 1 about 3 to 4 GPU-h; step 2 about 4 to 6 GPU-h after hy363 is batched; step 3 about 4 GPU-h (reviewer's estimates)", decide: "if the rule is <= .90 of the best uniform rounding with the interval below 1 on Nemotron or Qwen and beats the mask, then it is the contribution 2 candidate: real queues on three models and the length readout; if Qwen shows no rounding effect at any width or fold period, then stochastic rounding is reported as a published part, the line stops, and the user is asked about the floor at .50; otherwise (length moves, right % does not) report a length effect and credit nothing to allocation."}
blockers: []
```
