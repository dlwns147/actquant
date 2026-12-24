# Research review 1224-2145

## Recommendation

**Let steps 61 and 62 finish as frozen, and run one arm beside them now: A2 as a single static map for the whole sequence on the 634 items. Then tell the user the cause question is answered and ask to lift the hold on E-0193.** Do not open a head-hunt on the remaining 2.1-point "thinking" gap.

Why this arm, and why now:

- **It is the owed rival in its cheapest form.** Prior k12 (17:14) and the kit rule (19:45) both leave "one rule for the whole sequence at equal bytes" owed. I found no whole-sequence A2 run in `log.md`, `plan.md` or `jobs.jsonl`; A2 appears only as the answer half of S3.
- **The switch's thinking half is its weak half.** F1's closing effect E is 11.3 against HX1017's 3.55, yet its thinking is no better:

| Thinking map | Puzzles cut while thinking |
|---|---|
| F1 | 9.0–9.5 % |
| F1 + compensation | 7.3 % |
| HX1017 | 7.8 % |
| HX1017 + compensation (HC) | 5.7–6.0 % |

  Answering the same compensated F1 thinking with HC gives exactly S3's 91.5, so the whole 2.1 points to HC sit in the thinking (step 59, 20:51). Maximising E buys nothing measurable beyond HX1017's dose.
- **Nothing on file shows the switch is needed.** HC is one static map at 93.6. S3 is two maps plus a re-encode at 91.5. The benchmark-level evidence for "forget while thinking" under compensation is DBX against DB7v, +4.3 [1.9, 6.6] (step 46), which used HX1017's 22 heads.

What each outcome changes:

- **Static A2 within 2 points of S3, per task.** The switch is unnecessary. The cause statement becomes one sentence: HX1017 is best because it keeps old content in the slow heads that hold pending obligations. The dynamic goal then inherits one cost per head and width, the loss of old content.
- **Static A2 clearly below S3, mainly by unfinished MATH.** The phase-dependent sign is shown on the benchmark, not only in exact-state models, and the switch earns its place. The thinking map should then be a bounded-E map rather than F1: F0, at half of F1's E, kept puzzles at 89.0.

Read the arm as cut / finished wrong / right, per task. A2 carries the layer-0 bound shared by F3, F3m and F3p, which all lost 9–10 points of MATH (step 54, 19:07), so a MATH drop alone does not separate the two outcomes.

**Against continuing the current course.** Steps 61 and 62 are right and stay. The risk is what follows them: another round of head localisation for about nine puzzles (7.3 against 5.7 % of 546). HC already equals the FP16 state at 7 MB, so that work cannot raise the 7 MB ceiling.

**The strongest alternative** is going straight to the dynamic goal. The user's order (04:05) forbids it until the cause is reported solved, so the fastest route there is to close this cleanly. Today's results already shape it:

- `sw194.py` is the re-encode primitive a time-varying state needs.
- The answer phase, where KV is largest, is when the state needs the most retention. A schedule that simply shrinks the state as tokens grow is therefore wrong-signed.
- The protection is cheap: the 17 heads cost +22 KB (step 59).
- The first cell after the hold lifts is still HC state with KV 2 bit against KV 3 bit, per task (last review D2, never run).

## Progress

**Six hours (15:45–21:33).** About 240 runs, with frozen rules and forecasts throughout. This was the strongest window of the three days.

- **Both of the last review's tests ran and decided.**
  - DBX (step 46, two seeds): 89.9 against HC 93.6, −3.7 [−5.0, −2.4]. A third factor exists.
  - Steps 43, 47 and 48: F1's lost puzzles are made by the answer's writes. Exact answer writes give 100 %, the deductions are there (100 % of cells right once the solution key is supplied), and F1's loss of old content alone on an exact state breaks more answers than the real codec (63.4 against 78.1 right).
- **The third factor is the same quantity with the opposite sign.** Loss of old content helps the model stop thinking and makes it drop pending structure while answering.
  - Head (18,8) holds "no raw new line in a string" (step 56).
  - Head (22,13) holds "a bare quote ends the string" (step 57).
  - Seventeen heads in layers 16–23, which HX1017 keeps at 3 bits, hold "the solution follows": +1.33 put in, −1.39 taken out (step 59).
  - It is their retention, not their writes: +2.76 and +2.24 against 0.00 (steps 60, 60b).
- **A construction from the causes alone reached HX1017.** S3 is 91.5 against 90.3, +1.2 [−0.6, 2.9] (r720).
- **HC is confirmed on two seeds** as the best 7 MB plan: 93.6 against 90.3, +3.3 [2.1, 4.6] (r590).
- **What failed.** The summed structural score (step 44), the single static protected map F3 (85.5), and S1 and S2.

**Three days.** 12-22 read-shaped rounding; 12-23 weak writes; 12-24 stopping, then forgetting, then compensation, then the answer-phase retention. The chain from HX1017's accuracy to named heads and one measured quantity is now nearly closed.

**Left open.**

- The real packed switch (step 61, running).
- Fresh puzzles (step 62, references running).
- S3 is one seed.
- Stochastic rounding against the compensation, and GGA+PW and STEPQuant at equal bytes, are still owed.
- All answer-phase evidence comes from one output schema, the ZebraLogic JSON.
- MATH is 88 items.

**Root cause of what stalls.** Ideas and tests are fast. The finish line moves: each verdict opens a finer question, and the budget grew from 30 to 280 GPU-h in a day. The objective E was also kept as the thinking rule after it was shown to overshoot (F1, E77) and to saturate.

## Uncertainties

- I read `log.md`, `plan.md`, `results.jsonl`, `goal_sources.md` and the top of `RESEARCH.md`. I could not locate the raw `step59_S3.txt` or `step53b.txt`, so the numbers are as logged. I ran nothing.
- I made no new literature search; priors k12 and k14 (17:14, 20:48) cover this ground and I rely on them.
- My expectation is that static A2 loses on MATH by unfinished texts. That is a guess from DB7v's 85.8, not a measurement.
- The `RESEARCH.md` header is dated 02:31 and does not carry today's results.

```review
direction: {next: "Finish steps 61 and 62 as frozen; add A2 (compensated) as ONE static map for the whole sequence on the 634 items, then report the cause to the user and ask to lift the E-0193 hold; no head-hunt on the 2.1-point thinking gap", why: "The owed whole-sequence rival is unmeasured, and F1's thinking is no better than HX1017's despite 3x the closing effect, so the switch may be unnecessary; HC already equals the FP16 state at 7 MB, so further state localisation cannot raise the ceiling", evidence: "E-0194 log.md: r720 S3 91.5 vs HX1017 90.3 (+1.2 [-0.6, 2.9]), vs HC 93.6 (-2.1 [-3.7, -0.6]), S2H - S3 0.0 [-1.1, 1.1]; puzzles cut F1u 7.3 vs HC 5.7 %; E 11.3 vs 3.55 (step 54 note 18:28); r590 HC 93.6 vs 90.3 (+3.3 [2.1, 4.6]); r603 DBX - HC -3.7 [-5.0, -2.4]; steps 60/60b +2.76, +2.24, writes 0.00; k12 rival owed (17:14, 19:45); no whole-sequence A2 run in log.md, plan.md, jobs.jsonl", test: "A2 static vs S3 (and SW of step 61), HX1017 and HC on the 634 items, end rule, paired by item, per task, split cut / finished wrong / right", cost: "2.8 GPU-h, about half an hour of wall time; about 3 GPU-h more if it also runs once on the 546 fresh puzzles", decide: "if A2 static - S3 has its lower bound above -2 pooled and per task then drop the switch, state the cause as retention in obligation-holding slow heads, and carry loss of old content as the state cost into the dynamic goal; otherwise the phase sign is shown on the benchmark, keep the switch with a bounded-E thinking map (F0-like) instead of F1, and report that"}
blockers: []
```
