# Research review 1225-0345 (2 of 2 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-25 03:00.
Reviewers: codex, claude (Gemini is off in kit.json: Gemini sits out).

Choose on the wake that shows it: `python3 scripts/lab.py choose 1225-0345 <D1 | D2 | both | "own: ..."> --why "..." --test "<the next decisive test>"` (one answer per review, the root decisions.jsonl). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## D1 (direction)
- next: Join step 65 checkpoint correctness to step 62 final outcomes by puzzle size, then elicit both plans through the same answer allocation at 8,192 tokens on difficult development puzzles. Use step 66 to choose a fixed-width retention intervention only where accuracy diverges.
- why: The independently constructed switch matches deployed HX1017, but HC retains an equal-compensation advantage. The large early stopping difference occurs mostly on already answerable puzzles, while the remaining accuracy deficit concentrates on five- and six-house puzzles.
- evidence: E-0194/log.md r800 SW 92.35 vs HC 93.6; r853 SW minus HX +0.54 [-1.34,2.41], minus HC -1.74 [-3.89,0.40]; r856 HC alone closed on 101 puzzles and SW yielded 101 correct tables, both still thinking 148 vs 133 correct then 176 vs 171 finally; size67.py at 03:07 large-puzzle SW deficit 4.7 [0.8,8.7].
- test: Decompose paired checkpoint-to-final correctness into gains, losses and cuts using saved grades. Check the divergence at 8,192 with a common A2 reader and repeated-answer controls. Intervene on retention before or after the divergence at fixed widths, using the complementary layer band as control.; cost: Zero GPU-hours for saved grades, estimated 1-3 GPU-hours for the common checkpoint and controls, then a few GPU-hours for targeted continuation if warranted.
- decide: If SW loses obtainable answers, test retention after acquisition. If it acquires them later, intervene earlier. If correct-to-cut dominates, compare a common forced answer. If no reproducible correctness deficit remains, stop the layer search, report the construction with its limits and verify one-store peak memory.

### D1: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Find out whether HX1017 preserves progress on difficult puzzles better than the new allocation, before trying to reproduce its faster stopping.** Finish step 66, but make the next causal experiment depend on correctness during reasoning.

The project has reached an important milestone. A plan constructed without benchmark accuracy matches the deployed heuristic on previously unused items. What remains unexplained is why the heuristic performs better when both receive the same write correction. The latest evidence locates that remaining difference much more narrowly than the current experiment does.

The cheapest next observation costs no GPU time. Join the saved answers at 4,096 tokens to the final answers by puzzle, separately for five- and six-house puzzles. Count how often each plan:

- Already produces the correct table and subsequently loses it.
- Cannot produce the correct table yet and subsequently acquires it.
- Produces the correct table early but runs into the generation limit.

Then intervene on the part of the trajectory where the difference appears. That gives the project a causal question whose answer can change the allocation rule.

#### What changed in six hours

#### The previous review's chosen experiment established when the switch helps

The researcher followed both reviewers' recommendation to test A2, the answer allocation, throughout generation.

| Allocation | Development accuracy, two seeds |
|---|---:|
| HX1017 with write compensation (HC) | 93.6% |
| F1 thinking → A2 answering, compensated (SW) | 92.35% |
| Static compensated A2 | 90.55% |
| Deployed HX1017 | 90.3% |

SW beat static A2 by 1.8 points [0.55, 3.15]. The entire advantage came from MATH, +13.1 points [6.8, 19.3]. On ZebraLogic the difference was 0.0 [−1.0, 1.0]. Carrying the actual state across the switch worked, even improving slightly over reconstructing it from the text.

`experiments/E-0194/log.md`, r765 at 22:09, r785 at 22:56, r800 at 23:41.

The follow-up changed the interpretation. Giving every unfinished MATH text a forced answer at 14,336 tokens reduced the static A2 deficit from 13.1 to 1.7 points. Static A2 reached 96.6%, SW and HC 98.3%. Of A2's 38 unfinished texts, 34 yielded the right answer under intervention.

The switch earns its place under natural generation on these items. Most of that benefit can also be obtained by controlling when reasoning ends.

`E-0194/log.md`, r813 at 23:44.

#### Independent confirmation succeeded against the deployed heuristic

The frozen candidate was subsequently evaluated once on 546 previously unused puzzles and 200 previously unused MATH questions.

| Plan | Accuracy | Difference from SW |
|---|---:|---:|
| HC | 76.7% | +1.74 [−0.40, 3.89] |
| SW | 74.9% | — |
| Deployed HX1017 | 74.4% | −0.54 [−2.41, 1.34] |

SW met the prespecified noninferiority rule against deployed HX1017. This is the strongest result of the six hours. The explanation has now produced a working construction that transfers beyond the development items.

There are three qualifications.

1. SW receives write compensation. The deployed reference does not. With compensation on both sides HC leads on development by 1.26 [0.16, 2.37] and on the new items by an uncertain 1.74.
2. The new evaluation has one seed. Its MATH questions are considerably harder than the development set.
3. The carried switch used two stores. Its measured memory peak remains outstanding. The researcher correctly withdrew the equal-peak interpretation.

`E-0194/log.md`, 21:49, r800 and r853 at 01:49. `E-0194/plan.md`, steps 62–63.

I would report this milestone to the user now, with the remaining placement question explicit. The evidence supports a substantial causal explanation and an independently successful construction. It does not establish that the placement problem is solved under equal treatment.

#### The strongest new observation concerns the difference between progress and stopping

On the 200 new MATH questions, a common forced answer changed the results dramatically.

| Plan | Natural | Forced at 14,336 |
|---|---:|---:|
| HX1017 | 23.5% | 64.5% |
| HC | 30.0% | 67.0% |
| SW | 26.5% | 69.0% |

Every arm recovered 37–42.5 points. No pairwise accuracy difference remained statistically resolved. The intervals are still wide enough to allow consequential differences.

Puzzles behaved differently. Opening the table directly at the late deadline recovered only 19 of 87 unfinished SW texts and 23 of 84 HC texts. Across the full development set the SW deficit changed from 1.10 to 0.92 points. Most late puzzle failures were still failures under direct answer elicitation.

`E-0194/log.md`, r848 at 02:10, steps 64z and 64y at 00:36 and 01:23.

Step 65 then exposed a distinction within puzzles themselves.

- By 4,096 tokens HC had stopped on 55.7%, SW on 43.2%. The gap was 12.5 points.
- Correct answers obtainable by that point were 88.5% and 85.9%. The gap was 2.6 [0.7, 4.6].
- On all 101 puzzles where HC alone had stopped, SW could already produce the correct table.
- Among the 209 where both were still reasoning, HC could produce 148 correct tables and SW 133. Their final correct counts were 176 and 171.

The last comparison is especially useful. **The early speed difference and the eventual accuracy difference occur largely on different puzzles.** Moreover, among the 209 jointly unfinished puzzles, SW gained 38 net correct answers after the checkpoint while HC gained 28. SW recovered ten of its fifteen-answer early deficit. We do not yet know the separate numbers of gains and losses behind those net changes.

The 03:07 analysis concentrates the remaining problem further. On the pooled development and new items, SW trails HC by 4.7 points [0.8, 8.7] on 264 puzzles with five or six houses. There is essentially no difference on smaller puzzles. The stopping delay occurs across sizes.

`E-0194/log.md`, r854–r856 at 02:56 and `size67.py` analysis at 03:07. The size split is exploratory.

#### Why the preceding three days matter

The project has repeatedly found a useful intermediate measurement and then discovered that improving it alone does not explain generated accuracy.

**December 22 — local fidelity failed to predict completion.** Q9 reduced forced KL substantially while increasing failures to finish. The comparison with HX1017 produced 37 Q9-only cap hits against 16 in the opposite direction. Work on switching the writes during generation was the right response. It moved the investigation from measuring stored error to asking which ongoing errors change the model's behavior.

`experiments/E-0187/log.md`, December 22, and `decisions.jsonl`, 12-22 16:56 and 21:51.

**December 23 — predicting completion failed to predict correctness.** HG7 reached the HX1017 completion rate on independent prompts. On the benchmark it scored 85.5 against 89.6, with virtually equal cap rates and 5.8 versus 1.9% finished wrong. The subsequent fixed-width interventions were more informative. Compensating weak writes in W5S restored 2.36 nats of the 2.59-nat deficit immediately before closing. Correcting old-content retention alone did not.

`experiments/E-0190/log.md`, r64–r65. `E-0191/log.md`, r153 and r159.

**December 24 — the direction of useful forgetting depends on what the model is doing.** Several experiments established different parts of this account.

- Moving the same losses of old content among heads of similar speed destroyed a 17.2-point completion advantage. Memory duration alone does not identify the beneficial heads.
- With corrected writes, the C9/D9 twins differed by 19.3 points on MATH and zero on puzzles. Selective forgetting helps the model leave reasoning.
- Exact writes during the answer recovered the broken F1 puzzle outputs. Restoring all earlier state as well gave no additional benefit on that sample.
- On common answer histories, protecting the 17 late-layer heads that HX1017 holds wider improved the log-odds of continuing the solution by 1.33. The independently constructed A2 achieved +1.94.

`RESEARCH.md`, December 24 at 05:34. `E-0194/log.md`, r359, r536, r538 and r719.

Together these give a credible explanation of much of HX1017's advantage. It avoids weak updates, permits useful forgetting during reasoning, and retains content needed for structured answers. A single global error price struggles because the value of retaining the same content changes during generation.

This matters for the ultimate dynamic memory goal. The project already measured a separate conversion mechanism in KV. Removing the attention-score gain introduced by narrowing restored 11.6 of 14.9 lost points on 121 forked texts (`E-0193/log.md`, r27). That finding remains valuable. The user's explicit December 24 04:05 instruction keeps that investigation on hold until the state question is resolved (`process/goal_sources.md`).

#### Where progress is being lost

I see little evidence of a shortage of ideas or slow execution this window. The researcher completed the missing control, a second seed, independent confirmation, and multiple discriminating interventions in six hours.

The main loss is **choosing the next mechanism from the largest behavioral difference without first checking whether that difference accounts for the remaining accuracy loss**.

Step 66 illustrates the risk. It asks whether replacing F1's mean retention law with HX1017's in layers 8–15 restores early stopping. It has a sensible reproduction gate and a complementary layer control. The working hypothesis is grounded in an appreciable difference, 83 versus 34 heads losing over half their old content in those layers.

But the endpoint is stopping at 4,096. Step 65 subsequently showed that the largest difference at exactly that endpoint occurs on 101 puzzles for which SW can already produce every correct answer. The experiment can validly explain speed. A successful result alone would provide little justification for changing widths to improve accuracy.

There is also precedent for caution with mean-law experiments. For DB7's two-bit heads, the real codec lagged the corresponding mean-law intervention by 8.5 completion points [4.8, 12.5]. The distinction between deterministic retention and the residual write error has already mattered.

`E-0194/plan.md`, step 66. `E-0194/log.md`, 02:06–03:41. `E-0192/log.md`, r45.

At the review cutoff HU, FU and FUm had completed. The last FUr part was assigned to r861. I found no scored step 66 verdict. The recorded r860 termination was deliberate after its first three parts were retrieved. There is no established blocker.

#### The next six hours

#### 1. Recover the missing correctness transitions immediately

Use the existing step 65 forced grades and step 62 natural grades, joined by item. `E-0194/code/score65.py` already constructs both dictionaries. `code/size67.py` provides the size split.

For each plan, tabulate the following on all puzzles and separately on five- and six-house puzzles.

| At 4,096 | Final outcome | Interpretation to test |
|---|---|---|
| Right | Right | Retained or recovered |
| Right | Cut | Failure to deliver a previously obtainable answer |
| Right | Finished wrong | Possible loss or answer corruption |
| Wrong | Right | Subsequent progress |
| Wrong | Cut or finished wrong | Persistent difficulty |

The exact decomposition is useful here. Final accuracy equals checkpoint accuracy plus wrong-to-right transitions minus right-to-wrong-or-cut transitions. Report paired differences and item-bootstrap intervals, keeping development and previously unused results separate wherever available.

Use the full size-defined groups for the main comparison. Conditioning on both plans still thinking is informative descriptively, but the plans themselves change membership in that group.

The existing forced answers use different answer allocations. Therefore a right-to-wrong transition is evidence about answer availability under the protocol. It does not by itself establish loss of a stored deduction.

#### 2. Buy one intermediate observation on the difficult puzzles

On the development five- and six-house puzzles, elicit tables at 8,192 tokens from both natural trajectories with the **same answer allocation and opening**. Retain natural results for already finished items. Use A2 for both as the common reader and check the intervention on naturally correct HC histories.

The timing comes directly from `size67.py`. At 8,192 the large-puzzle stopping deficit remains 9.1 points on development and 15.9 on the new items. By 12,288 the curves approach one another. There is meaningful reasoning left to observe at 8,192.

Record table accuracy, wrong-cell counts, cap outcomes, and the probability of closing on those histories. Repeat a small sample of apparent correctness reversals with another answer seed to estimate how much the reader itself varies.

This last control has independent support. Nguyen et al.'s [Early Stopping in Large Reasoning Models](https://arxiv.org/abs/2611.00166) reports correctness reversals exceeding a fitted decoding-noise baseline in selected settings and continued reasoning after forced termination. That makes the trajectory question worth asking here. Their result does not establish the same behavior in this codec.

#### 3. Let the outcome choose the intervention

- **If SW disproportionately loses previously obtainable answers**, replay common F1 histories from the checkpoint with the real codec and fixed widths. Change only the old-content retention term in the band identified by step 66, with the complementary band as control. Measure subsequent table correctness and final accuracy as well as stopping. This tests whether selective retention protects usable deductions.
- **If SW mainly acquires correct answers later**, move the same intervention earlier, before the observed deficit develops. A late stopping repair has little prospect of correcting a deficit already present at the checkpoint.
- **If the difference is predominantly correct-to-cut**, test a common forced answer on exactly that trajectory distribution. Give HC the identical rule. The relevant comparison is whether the remaining advantage survives a simple remedy available to both.
- **If no reproducible difference survives**, stop pursuing the narrow layer explanation for accuracy. Report the successful construction and the uncertainty against HC. Spend the remaining effort establishing the actual peak memory of the carried switch.

A positive step 66 result should determine which intervention to try first. A failed reproduction gate redirects the experiment to the real codec's residual error. Neither outcome warrants another allocation search on its own.

I estimate zero GPU-hours for the first analysis and roughly 1–3 GPU-hours for the intermediate checkpoint and reader controls, based on r854–r856. A targeted continuation experiment should fit within another few GPU-hours if restricted to the relevant development histories. These are planning estimates. The number of eligible histories and replay throughput remain uncertain.

#### Strongest alternative

**A single retention-oriented static allocation with a common answer deadline** could make switching unnecessary. This is now a serious rival because the last review's comparison showed equal puzzle accuracy and because forcing an answer removed most of the development MATH difference.

The project's own literature check already classified this combination as prior art and a required rival (`E-0194/prior/k15/decision.md`, 23:48). The mechanism of interest is whether the best allocation changes once the generator has a deadline.

The cheapest observation that could change my recommendation is static A2 with compensation on the 200 harder MATH items, scored both naturally and with the same forced box used in r848. The existing SW and HC answers supply both references. Freeze A2 and the stopping rule before running. Treat this as a follow-up on a now-examined set.

If static A2 remains competitive with SW and HC under that deadline, its one-store simplicity becomes compelling, and the next substantial comparison should include the published retention allocation and GGA+PW under the same condition. If it loses materially even with the deadline, the phase-dependent allocation has a stronger justification. No amount of development-set recovery on the original 88 questions settles that question.

I rank the difficult-puzzle analysis first because it is cheaper, addresses the remaining equal-compensation discrepancy directly, and distinguishes mechanisms that imply opposite design decisions. The static deadline comparison can proceed alongside it if resources permit.

#### Assessment against the goal

The project can now give the user an affirmative answer about whether the identified mechanisms have produced a useful solution. It can also explain precisely what remains unresolved.

The independent construction matches deployed HX1017 under the frozen criterion. The evidence for weak-update correction, beneficial forgetting during reasoning, and protection during answering is substantial. Equal-compensation placement, actual switch peak memory, and the advantage over published allocations given the same deadline remain open.

The next advance should be a rule for deciding **when retaining content is worth its bytes because it changes the obtainable answer**. That would carry directly into the eventual shrinking state/KV problem. An explanation of early stopping alone would leave that decision unresolved.

## D2 (direction)
- next: Read step 66 and stop there (no band hunt on large puzzles); report to the user that the cause-built plan equals HX1017 on never-used items, with the HC limit, and ask about the E-0193 hold; meanwhile build from stored records the accuracy vs peak-memory table over (plan, KV bits, stop T), then fill its missing cells
- why: At 7 MB the plans differ mostly by ending, which a published stop removes; KV grows with tokens and is most of the memory, so 'stop earlier, KV wide' is the unmeasured strongest rival of narrowing over time, and the remaining state line chases about 8 items
- evidence: E-0194 log.md: r853 SW 74.9 vs HX1017 74.4 (+0.54 [-1.34, 2.41]), vs HC -1.74 [-3.89, 0.40]; r800 SW - A2 +1.8 [0.55, 3.15], SW - HC -1.26 [-2.37, -0.16]; r813 forced maths 96.6 / 98.3 / 98.3; r848 stop +37 to +42.5, no pair differs; r17 step 1d HX1017 forced at 4,096 = 92.0 vs natural 86.4; r856 puzzles in hand at 4,096 HC 88.5 / SW 85.9; size67 gap all in 5-6 houses -4.7 [-8.7, -0.8]; p24 60 of 68 early closures without accuracy gain; E-0193 r24 KV3 - KV2 18.9 -> 4.2 forced, r27 GAIN +11.6 of 14.9; arXiv 2510.10964, 2606.00206
- test: Stage 1 (records): accuracy vs computed peak bytes for cells (plan, KV bits, T) by maths / small puzzles / 5-6 house puzzles. Stage 2 (after the hold is lifted): HC state with KV 3 bit, 4 bit, bf16 generated to 4,096 and 8,192 then forced to answer on the 634 items, against the best narrowing arm at equal peak; beside it GGA+PW with the same stop from the stored E-0189 texts; cost: Stage 1 no GPU; stage 2 about 6-8 GPU-h; GGA+PW forced about 0.4 GPU-h
- decide: if stop-earlier with wide KV matches or beats narrowing at equal peak on every task then tell the user the goal as worded is dominated by a deadline and reset it before building; otherwise narrowing has its place on the texts that need the tokens (large puzzles), and the method to build is the per-text choice of stop or narrow-and-continue with answer-phase retention as the state cost

### D2: the reviewer's whole analysis (read it all before choosing)

#### Research review 1225-0345

#### Recommendation

**Tell the user the cause question has reached their own criterion, stop localising the stop, and make the next measurement the accuracy-versus-peak-memory frontier with the deadline as a variable.** Start with the part that needs only stored records.

Three reasons this is the right move now:

1. **The user's criterion is met, with one limit to state.** The criterion (12-24 04:04, `process/goal_sources.md:175`) is that a cause counts when a rule built from it, without accuracy, gives as good a plan.
   - Step 62 met its frozen rule on 746 never-used items: switch 74.9 against HX1017 74.4, +0.54 [-1.34, 2.41] (r853, 01:49).
   - The limit: with the same compensation the hand-found widths (HC) are still ahead, by 1.26 [0.16, 2.37] on the 634 items and by 1.74 [-0.40, 3.89] on the never-used ones.
   - Whether that closes the question, and whether the hold on E-0193 is lifted, is the user's call. They have not been told yet.

2. **What the plans still differ by at 7 MB is mostly ending, and a published stop removes it.**
   - Maths, 88 items, two seeds, one stop at 14,336: static A2 96.6, switch 98.3, HC 98.3 (step 64, r813).
   - Never-used maths: the stop lifts every plan by 37 to 42.5 points and no pair differs (step 64m, r848).
   - The FP16 state and KV 2-bit showed the same on 12-24: the state gap goes from -13.6 to 0.0, and the KV3 - KV2 gap from 18.9 to 4.2 (E-0193 r24, 04:06).
   - Puzzles are different. A stop gives at most a point (steps 64z, 64y), and what survives is answer-phase retention: finished-wrong answers fall from 16.2 % to 0.3 % (step 61, r765).

3. **The current line is now chasing about eight items.** Step 66 and partner p24's follow-up aim at the 1.26 points between the switch and HC.
   - That gap sits entirely in 5 to 6 house puzzles: -4.7 [-8.7, -0.8] on 264 items (size67, 03:07).
   - Step 66's endpoint is closing by 4,096 tokens. p24 showed 60 of HC's 68 extra early closures fall where HC has no accuracy advantage.
   - So step 66 can explain shorter texts but not the accuracy gap. Read it, record it, and do not open the band hunt on large puzzles.

#### The idea the records already contain

Tokens are the memory, and the state is not.

- The state is 7 MB of a budget near 99 MB; the KV pool is the rest and grows with every token (E-0193 `log.md:10`, as logged; I did not verify the bytes).
- Step 1d (r17, 12-24 06:15) gives HX1017 on maths forced to answer at T tokens: 79.2 at 2,048, 92.0 at 4,096, 93.9 at 8,192, 95.5 at 14,336. Natural at 16,384 is 86.4.
- So a stop at 4,096 beats the natural run while holding a quarter of the KV.
- Step 65 (r856) gives puzzles with the table opened at 4,096: HC 88.5 and switch 85.9 in hand, against about 93 natural.

The goal is to narrow the state and KV as tokens grow at fixed memory. Its strongest rival is therefore not a static plan or PM-KVQ. It is "stop earlier and keep the KV wide", and nobody has put it on the same axis.

Prior k15 took the deadline as a common condition (23:48). That is right but does not go far enough: the deadline should be a knob that trades against bits, not a fixed 14,336.

Outside work points the same way:

- [Not All Bits Are Equal](https://arxiv.org/html/2510.10964v1) charges memory as weights plus KV at the forced budget, on Qwen3. It finds KV eviction and quantisation move the frontier most under 10 GB, and that 2-bit KV still loses much. It has no recurrent state and no narrowing over time.
- [Quantized Reasoning Models Think They Need to Think Longer, but They Do Not](https://arxiv.org/abs/2606.00206) reports that up to 52 % of quantised failures held the right answer mid-way. Its fix is a logit penalty on "wait / but / alternatively", which cuts length by 12 to 23 %. This is a second published stop remedy; I read only the abstract summary.

Neither covers the niche that stays open here: items that need the tokens (5 to 6 house puzzles), where narrowing is the price of continuing to think.

#### The cheapest decisive test

**Stage 1, records only (no GPU, does not touch the hold).** Build one table of accuracy against computed peak bytes for cells (plan, KV bits, stop T).
- Sources: step 1d, steps 64, 64m, 64y, 65, the E-0108 grid, and E-0193 r13, r24, r27.
- Split it by maths, small puzzles and 5 to 6 house puzzles.
- Mark which cells are missing.

**Stage 2, after the user lifts the hold (about 6 to 8 GPU-h).** Fill the missing cells.
- Arms: HC state with KV 3 bit, KV 4 bit and bf16, generated to 4,096 and 8,192 tokens and then forced to answer, on the 634 items.
- Each arm costs a quarter to a half of a 2.8 GPU-h full run.
- Compare with the best narrowing arm on file at equal peak (GAIN, r27).

**What each outcome changes.**
- If "stop earlier, KV wide" matches or beats narrowing at equal peak on every task, the goal as worded is dominated by a published deadline. The user should hear that before more is built.
- If narrowing wins only on the large puzzles, that is the method's place. The decision to study becomes per text: stop, or narrow and go on. The table-opened probe from steps 64y and 65 is the signal for it, and answer-phase retention is the state cost to carry.

#### Against the alternatives

**Continuing (step 66, then the large-puzzle band).** It is honest work and nearly finished, but its prize is 1.3 points at a budget where HC already exists. Its model is a mean law without noise, read on speed. It serves the "why" question only on the part of it that the user's stated criterion does not require.

**The strongest unmeasured alternative.** The owed rivals under the same stop: GGA+PW and DAMP with a deadline at equal bytes (k15).
- The cheapest observation is to force the texts still thinking in the stored E-0189 GGA+PW generation, about 0.4 GPU-h, as step 64 did.
- I expect maths to level out and puzzles to keep their gap through broken answers. That is a guess from DB7 (95.1 forced on maths) and from F1's 16.2 % finished-wrong.
- It is worth buying, because it fixes what the state contribution is: if puzzles level too, state placement at 7 MB is not a lever at all.

#### Progress

**Six hours (21:45 to 03:41).** About 100 runs. Both reviewers' missing arm ran and decided.
- Static A2 against the switch, two seeds: 90.55 against 92.35, +1.8 [0.55, 3.15], all of it maths (+13.1) and none on puzzles (r800).
- Step 64 then showed the maths difference is ending, not solving: 34 of A2's 38 endless texts held the answer.
- The carried-state switch holds: 92.4 against replay 91.5 (r765).
- The frozen candidate went once to never-used items and met its rule (r853).
- Step 65 refuted the researcher's and Codex's shared guess: the cause-built thinking map stops later, it does not solve later (r856).
- Scoring stayed closed until candidates were fixed. Partners p20 to p24 each corrected a sentence that said more than was measured, and the corrections were taken.

**Three days.** 12-22: local fidelity does not predict long generation. 12-23: the write law matters more than widths. 12-24: forgetting helps ending and harms answering, and a plan built from that equals HX1017 as deployed. The chain from HX1017's score to mechanism is closed as far as the benchmark can resolve it.

**What the last direction left open.**
- The switch below HC (cut texts on large puzzles).
- A one-store switch with measured peak (B1); it is still owed if the switch is kept.
- Whether late puzzle texts are unsolved or solved and lost (64x gave no reading).
- One seed on never-used items.
- The rivals under the deadline.

**Root cause of the stall.** Not ideas and not speed. The benchmark at 7 MB with compensation is saturated, so the effects being chased are 1 to 2 points with intervals as wide. The endpoint is also natural accuracy at one cap, which mostly measures ending. The large effects on file are elsewhere: KV 2 against 3 bit lost 14.9 points, the conversion gain returned 11.6 of them, and the stop is worth 37 to 42 points. The budget went from 280 to 330 GPU-h on the small ones.

#### Uncertainties

- Numbers are as logged in `experiments/E-0194/log.md`, `plan.md`, `partner/p24.md` and `experiments/E-0193/log.md`. I opened no raw step files and ran nothing.
- Step 1d is 88 maths items at KV 3 bit. The curve against T for puzzles exists only at 4,096 and 14,336.
- The peak-byte figures for KV are the researcher's, and E-0193's are live bytes, not measured peak.
- `RESEARCH.md` is dated 12-24 02:31 and carries none of this.
- "Met the criterion" is my reading of the user's sentence; equality with HC is not shown.

Sources:
- [Not All Bits Are Equal (arXiv 2510.10964)](https://arxiv.org/html/2510.10964v1)
- [Quantized Reasoning Models Think They Need to Think Longer, but They Do Not (arXiv 2606.00206)](https://arxiv.org/abs/2606.00206)


## The researcher's choice
{"review": "process/review/1225-0345", "time": "2026-12-25 03:49", "chosen": "both", "why": "Step 66 ended after both reviews were written: its gate failed with the sign reversed, which is the branch D1 sends to the real codec's residual error; D1's free transition table is done (trans68.py). D2 is right that natural accuracy at one cap mostly measures ending and that the deadline must be a variable: its records-only table is built next. The hold on the dynamic goal stays the user's decision.", "test": "Same 546 puzzles: F1's widths with the codec's error beyond the mean law removed or put back by parts (engine identity control first): does closing by 4,096 go 47 -> 70, and does it give back at least half of the 4.7 points on 5 to 6 house puzzles; stop this line if not. Beside it accuracy against computed peak bytes over (plan, KV bits, stop)."}
