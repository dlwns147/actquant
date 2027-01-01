# Research review 0101-2145 (blind reviewer: claude)

## Recommendation

**Stop looking for a score or a state code inside the one-text setting. Size the setting the charter itself names, memory shared by a batch of texts, on the idle cards now, and put that number beside question 9.**

The one-text problem is closed by the project's own measurements, not by a missing idea.

- **At .60 nothing is left to win.** W4 alone minus the method is −1.3 [−4.3, 1.6] over the three tasks (`pool409.txt`). Removing all cuts returns −1.17 [−4.08, 1.75] (`read407.txt`).
- **At .50 the loss is bytes.** W4 alone minus the method is +6.0 [2.8, 9.1], but cuts inside the wall cost +0.83 [−1.96, 3.67]. The wall is the 2-bit floor, which no choice moves.
- **Order does not matter.** Three rules score 60.7 / 60.5 / 60.8 over four draws (step 406, r5263). Our head price lost to GGA's (step 383). Only delay earned anything (step 399, +2.68 lines), and delay is published (Downshift).

**Why which-unit never mattered.** A cut's damage grows with the tokens generated after it (step 294 test 0b rebuilt the real KL to .974 from cut ages). In one text every unit shares the same remaining length, so once cuts are delayed, prices differ only in second order. That is my reading of the record, not a measured result.

**Why a shared pool changes this.**

- **The first-order factor becomes a choice.** Texts differ in remaining length by orders of magnitude, and lowering is irreversible. Whose unit goes down is then the largest term in the price.
- **The state matters there.** By my arithmetic from the bytes in `ideas/i40/claude/answer.md`, an 8-bit state is about 15 MB, roughly 1,650 tokens of 4-bit KV. A young text is mostly state.
- **The room is large on file.** The same end widths held from the start cost 22.5 and 56.2 points of right lines on counters (step 295). The static row is 54.5 against about 75 at 4K .60 (r4463). In a full pool texts live under pressure from birth.
- **It is inside the goal.** Charter G-31 says memory "grows with batch x length". The user put it off on 12-28 10:46 ("나중에 확장할 일이지"), before steps 406 to 408 existed.
- **The published rival lives there.** I opened the Downshift abstract: shared engine, KV only, judged on SLO misses, no recurrent state, and no stated rule for whose cache is lowered.

**Cheapest decisive test (about 6 to 8 GPU-h, my estimate).** It assumes the engine accepts per-text cut tables, as the "291 tables" of step 406 suggest.

1. Simulate a full pool on the CPU from saved W4 text lengths, at .60 of the pooled uncompressed bytes.
2. Turn each text's share into a cap curve, then into tables for the existing engine.
3. Run two arms on 8K maths, 8K puzzles and KOR logic: E gives every text the same ratio from its first token; H gives bytes by true remaining length, as an oracle.

| Outcome | What it changes |
|---|---|
| W4 alone − E under 3 | Pressure from birth is free too. The pool is closed, and the least-memory claim of question 9 is all that is left. |
| H − E at least 3, interval above 0 | The pool has room for a score. Ask the user to bring it forward, then build the batch cap with Downshift's rule as rival and a remaining-length estimate in place of the oracle. |
| E loses and H does not help | The loss is exposure that no reallocation returns. Tell the user so. |

**Against continuing (wait for question 9).** The question advises changing the claim to "least memory at level answers". Three things weigh against it:

- It yields no score or quantizer, as its own text admits.
- It is not exclusive: the method leads PM-KVQ on @5 at .60 by +2.9 [−0.7, 6.4], and W4 alone leads @5 by +1.5 [−1.5, 4.6].
- It needs the .70 runs the user put off, and measured peak.

Seven questions are open in `status.txt`, and question 2 waited 2.5 days. Waiting may idle eight cards for a long time.

**Strongest unmeasured alternative.** Codex's 2×2 of the write rule before and after the first state cut (i40, 12 to 24 GPU-h). Every measured difference between the two write rules was in endings (r5207), so I would not buy it. Owed 91 (about 3 GPU-h) is worth running now: it decides whether question 9's first option is exclusive, and it is rival fidelity the user already ordered.

## Progress

**Six hours.** Every open line inside the setting was closed or bounded:

- Stochastic rounding on Falcon: +1.60 [0.18, 2.93], under the bar (step 403).
- Joint queue against a plain rule: open, then level (steps 404, 406).
- Write rule: +2.53 and +0.98, not split (step 405).
- KOR logic: no lead over @5 or @6 at .50, no lead at .60 (step 409).
- Residual correction: all six arms fail, four shown worse (step 410, `read410.txt`).
- More scale fits: .798 [.613, 1.039], bar not met (step 412).
- The .50 lead over @5 inside its own memory limit: +1.8 [−2.2, 5.8] (`pool202.txt`).

Nothing has run since 20:48.

**Three days.** The order search was exhausted (step 294). Once-in-9 storing was adopted, then dropped from the method. The stored-path price reached its KL ceiling and was retired. The rivals were rebuilt against their original code. The method is now published parts: delay, GGA's head cost, and a falling state that buys reach only.

**Last direction.** `last.md` here is review 1231-2145, although the log records three later reviews, so I judged from the log. Its tests are read: X leads all four rivals on counters; O passes at .50 but not at .60; the rounding line was closed by round i29.

**Root cause.** The problem as set is too small. With a 4-bit start and a 2-bit floor, .50 is the floor by construction and .60 is already lossless on these tasks. There was never 3 points for a score to win.

## Record missed

**The ceiling was measured last.** The W4-only row cost about 5 GPU-h. It was owed from 12-28 12:0x, asked as question 2 on 12-30 06:47, and run only on 01-01 18:04 after the user wrote "왜 믈어보는 거지?". Meanwhile the order, price and codec tests ran without a bound on their room.

- **Why it could happen:** the rule "decided settings only" (12-28) was applied to a reference row.
- **The one change:** a ceiling row under about 6 GPU-h is run and told, never asked, and no method test is chosen before its room is on file.
- **Same cause:** step 410 was chosen at 19:11, six minutes after step 407 showed no room at .60.

**GPU loss.** 27.1 of 150 gs14 card-hours in `gpu_use.txt` are mostly one-thread kernel launches. The cause is known and changes nothing here.

## Uncertainties

- I did not open raw outputs before 15:34 today; earlier numbers are as the log and Now state them.
- The GPU-h left are not on file where I looked (budget 1,700 set 01-01 01:13).
- The proxy keeps total bytes equal only in expectation, since lengths vary by draw.
- I read only the Downshift abstract; the log says its rule goes by request and layer order.
- I did not open DiffKV, which a search suggests varies compression by request and head.

Sources: [Downshift, arXiv 2612.18060](https://arxiv.org/abs/2612.18060), [DiffKV / LeanKV, arXiv 2412.03131](https://arxiv.org/html/2412.03131v3)

```review
direction: {next: "Size the shared-pool setting on the idle cards with the existing engine: a CPU pool simulation on saved W4 lengths gives each text a cap curve at .60 of pooled bytes; run arm E (equal ratio from the first token) and arm H (bytes by true remaining length, oracle) on 8K maths, 8K puzzles and KOR logic. Run owed 91 beside it. Put the result to the user with question 9.", why: "The one-text setting has no room for a score or state code: .60 is level with uncompressed state and KV, .50 is the 2-bit floor, and three order rules are level. In one text all units share one remaining length, so order is second order; in a pool remaining length differs by orders of magnitude and the state dominates young texts. Question 9's advised claim change yields no score and is not exclusive against PM-KVQ on @5.", evidence: "pool409.txt: W4 - method -1.3 [-4.3, 1.6] at .60, +6.0 [2.8, 9.1] at .50, method - @5 +2.9 [-0.7, 6.4], W4 - @5 +1.5 [-1.5, 4.6]; read407.txt: room -1.17 [-4.08, 1.75], cuts +0.83 [-1.96, 3.67]; r5263: 60.7 / 60.5 / 60.8; step 399 WHEN +2.68, WHICH nothing; step 295 +22.5 / +56.2; r4463 static 54.5; read410.txt; pool202.txt +1.8 [-2.2, 5.8]; CHARTER G-31; goal_sources 12-28 10:46; arXiv 2612.18060 abstract", test: "W4 alone - E and H - E, right at target length, paired items, 200 x 2 draws on maths and puzzles, 208 x 2 on KOR logic, bar 3 points", cost: "about 6 to 8 GPU-h plus a CPU table maker; owed 91 about 3 GPU-h (reviewer's estimates)", decide: "if H - E >= 3 with the interval above 0 then ask the user to bring the pool forward and build the batch cap with Downshift's rule as rival and an estimated remaining length; if W4 alone - E < 3 then the pool is closed and the least-memory claim is what remains; otherwise (E loses, H does not help) tell the user the loss is exposure no reallocation returns"}
blockers: []
```
