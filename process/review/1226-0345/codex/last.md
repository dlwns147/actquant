# Research review 1225-2145 (2 of 2 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-25 21:00.
Reviewers: codex, claude (Gemini is off in kit.json: Gemini sits out).

Choose on the wake that shows it: `python3 scripts/lab.py choose 1225-2145 <D1 | D2 | both | "own: ..."> --why "..." --test "<the next decisive test>"` (one answer per review, the root decisions.jsonl). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## D1 (direction)
- next: Read step 92 by its frozen rule, then make the mean law the width cost: freeze one parameter-free, two-sided function of each head's measured law (a, b, c per width), check with no GPU that it orders every law-only arm on file, then build a 7 MB plan from it by DP without HX1017 and run it beside DB7's widths with unbiased rounding. No reverse arm or further head cuts before that.
- why: The whole lead of HX1017 over DB7, stopping and solving, is in the deterministic mean law, which exists per head and width without a benchmark; yet every explanation so far is a set of heads found by contrast with HX1017 and cannot price a width. The one-sided keeping rule (A2) already falls short on maths twice. A published report shows the same signature (biased rounding of a recurrent state raises verbosity, unbiased rounding removes it), so unbiased rounding at DB7's widths is the rival to beat.
- evidence: E-0194 log.md: r1079 law alone DB7 54.3 / HX1017 76.3 / exact 77.0, share 1.01; r1081 deadline 80.8 / 92.4 / 93.8; r1076 compensated DB7 law 68.9, complete 76.7 vs 77.0; r1031 A2F - A2u -0.8 [-1.8, 0.2] under deadline; r1035 A2F - A2R +12.8; r1062 A2u - HC maths -6.0 [-11.5, -0.5]; 20:37 and 21:44 entries (HX1017 keeps more, b acts on decay); goal_card.md DB7 + quad dither 68.4 / 70.7 vs 53.2 / 66.8; arXiv 2604.12374 state-cache section
- test: Step 0, no GPU: the frozen function against right-by-8,192 (natural and deadline) of all law-only arms on file, plus the measured law of the dithered plans. Step 1, 634 items, seed 1, natural and deadline: L7r (DP plan, law only) vs H0r and D0r; L7c (real codec, compensated) vs HC; DBu (DB7 widths, unbiased codec) vs HC; cost: 0 GPU-h for step 0; about 10-12 GPU-h for step 1 (estimate from step 92's 9)
- decide: if L7r is within 2 of H0r in both readings and L7c within 2 of HC then the function is the cost model candidate: two seeds, never-used items, then 5 MB; if DBu is within 2 of HC then unbiased rounding is the strongest method at 7 MB and the cost model must be shown at smaller budgets; otherwise (step 0 cannot order the arms, or L7r fails while H0r passes) the law is not additive per head and step 92's interaction reading and the reverse arm on HX1017 come next

### D1: the reviewer's whole analysis (read it all before choosing)

#### Research review 1225-2145

#### Recommendation

**Let step 92 finish, then stop cutting by head sets and turn the mean law into the width cost itself.** Build a 7 MB plan from the law table alone, without HX1017, and test it against HX1017 and against "DB7's widths plus unbiased rounding".

Why now:

1. **The cause now sits in a quantity that exists for every head and width without any benchmark.**
   - With no residual at all, DB7's mean law alone gives 54.3 right by 8,192 against 77.0 for the exact state. HX1017's law gives 76.3 (r1079, 20:43).
   - The law carries 1.01 of the 21.8-point lead.
   - Under the deadline the law carries the solving part too: 92.4 against 80.8, exact 93.8 (r1081, 21:32).
   - The residual is small next to it: about 2 to 7 points naturally, 1.7 [0.2, 3.5] in HX1017 under the deadline, and about 10 items in each plan on the 122 common items (p42, 21:44).
   - The laws are composed from uniform-width maps (`plan.md`, step 91 limits), so a table of a, b, c per head and width should already be on file. That is the raw material of the benchmark-free cost the goal asks for (`goal_card.md`, G-80).

2. **Step 92 as planned leads back into hindsight sets.**
   - Its K56 and F16 arms are heads picked by comparing with HX1017; the plan itself says "this explains, it is not a rule" (`plan.md`, step 92).
   - Its unfrozen continuation is the reverse arm on HX1017 and more cuts.
   - The last three days produced the same kind of object each time: 22, 17, 28, 76, 187, and now 56 and 16 heads. None can price a width in a plan that was never compared with HX1017.

3. **The one-sided rule from the law has already been tried and falls short.**
   - A2 is "least loss of old content, compensated" (`plan.md`, step 59 area).
   - It is 9.2 behind HC naturally and loses maths under the deadline twice: -3.4 on development (r1031) and -6.0 [-11.5, -0.5] on never-used items (r1062).
   - The 20:37 and 21:44 entries say why a one-sided rule is wrong: b acts on native decay and erasure, so HX1017's weaker b in slow heads is extra keeping, and by count HX1017 keeps more than DB7.
   - My hypothesis, not on file: what matters is the two-sided mismatch of each head's memory against the exact state's, too short or too long. DB7 is too short in the 56 heads. A2 may be too long, which would explain why it does not stop, why A2F repairs it, and why A2R (the same dose in other heads) is worse than none (r1035).

#### The test

**Step 0, no GPU, about an hour.**
- Freeze one parameter-free function of (a, b, c) per head and width before looking at any score. My candidate is the distortion of the head's response to a write at lag n, summed over the head's native memory length, signed and two-sided.
- Compute it for every law-only arm on file: EE, H0r, H0c, D0r, D0c, the four step 92 arms, and the earlier ones (FU of step 66; TA, TW, TD, TX of steps 58-59; XL, XA).
- Add A2's and A2R's measured laws.
- Check whether one function orders them the way right-by-8,192 does, natural and under the deadline. Accuracy stays a verdict; no weight is fitted (G-89).
- Also from records: measure the law of DB7 + quad dither and HX1017 + quad, to see whether unbiased rounding cancels the law.

**Step 1, about 10 to 12 GPU-h (my estimate from step 92's 9), 634 items, seed 1, natural and deadline.**
- L7r: a DP at 7 MB under the frozen function, run as a law-only arm, against H0r and D0r.
- L7c: the same widths in the real codec with compensation, against HC.
- DBu: DB7's widths with the unbiased codec on file (quad dither or stochastic rounding), read on the same endpoints. If its 16,384-token texts from E-0170 or E-0173 are on the same items, right-by-8,192 costs nothing.

**What each outcome changes.**
- **L7r within 2 of H0r in both readings, at least 15 above D0r, and L7c within 2 of HC:** the function is the cost model candidate. Confirm with two seeds and never-used items, then go to 5 MB, where no accuracy-picked plan exists and the rule has to earn its place.
- **Step 0 cannot order the arms on file, or L7r fails while H0r passes:** the law is the cause but not additive per head. Then step 92's interaction reading matters, and the reverse arm on HX1017 is the right next cut.
- **DBu within 2 of HC:** a published remedy removes the gap at 7 MB. Unbiased rounding becomes the strongest method, widths matter only through the residual, and the cost model must be shown at smaller budgets.

#### Against continuing, and the strongest alternative

**Continuing.** Step 92 is valid and cheap; read it by its frozen rule. Its result becomes one more retrodiction target for step 0. Do not launch the reverse arm or more head cuts before step 0.

**Strongest alternative nobody has measured on these endpoints: cancel the law instead of pricing it.**
- The [Nemotron 3 Super report](https://arxiv.org/html/2604.12374) (section on Mamba state quantization, opened) describes the same signature in another hybrid. Casting the state cache to FP16 with round-to-nearest left accuracy flat (72.9 to 73.2) but raised verbosity by 37 to 40 %. The authors attribute it to rounding bias that compounds through the recurrence, and stochastic rounding brought verbosity back to within 2 %.
- That is "delays the stop, barely changes the answer" with an unbiased-rounding fix. It supports the problem mattering outside this project, and it names the rival any law-based rule must beat.
- The records already hint at it at the cap: DB7 + subtractive quad dither is 68.4 / 70.7 against DB7's 53.2 / 66.8 (`goal_card.md`, E-0170).
- The cheapest observation is the DBu arm above plus the law of the dithered plans.
- The other sources the search returned I did not open, so I do not cite them.

#### Progress

**Six hours (15:48 to 21:44).** About 65 runs, steps 83 to 92. Both of the last review's directions were tested and both changed the picture.

- **Step 85 (r1031):** under one deadline, added forgetting is worth nothing: A2F - A2u -0.8 [-1.8, 0.2] against +9.9 naturally. The 15:00 claim "the cause is found" would have been wrong, and it was rightly not sent.
- **Step 83 (r1033):** the place of the noise is not shown, +0.8 [-1.4, 3.0]. The 6-bit band map was correctly not run.
- **Step 84 (r1035):** which heads forget matters, +12.8 [10.4, 15.2].
- **Steps 87 and 88 (r1039, r1059, r1062):** about five sixths of HX1017's lead over DB7 is stopping. The rest is real solving: +18 items [10, 27] with an exact reader.
- **Never-used items (r1062):** the cause is confirmed pooled (+22.1 to +5.9) but not on hard maths, where the deadline gap is +11.0. The remedy "keeping map plus deadline" is not confirmed (-1.6, maths -6.0).
- **len90 (19:11):** DB7 is 24.8 below the exact state and HX1017 is 3.0 below. HX1017's lead is damage avoided, not a benefit added.
- **Step 91 (r1079, r1076, r1081):** the damage is the mean law, for stopping and for solving.

**Three days.**
- 12-22: local fidelity does not predict completion.
- 12-23: the write law matters more than widths.
- 12-24: forgetting helps thinking and harms answering.
- 12-25 morning: forgetting plus middle-band noise.
- 12-25 evening: both of those are consequences. The cause is DB7's systematic law, and HX1017 is the plan whose law happens to be near the exact one.

**What the last direction established and left open.**
- Established: right answers under one deadline is the correct quality measure, and forgetting is a stopping remedy only.
- Open: which part of the law does the damage (step 92). Also not understood: D0r breaks more JSON without the residual than with it (5.0 against 0.6 points, 21:32).
- Never tested: any rule that builds a plan from the law without HX1017; an unbiased codec on these endpoints; anything in bytes below 7 MB.

**Root cause of the stall.** It is not speed. Until 19:14 every arm ran the real codec, so law and residual moved together, and three explanations were built and withdrawn in a day. Step 91 was the first test that replaced a part by its ideal version against the exact state, and it settled in two hours what the head-set contrasts had not. The remaining weak link is the step from cause to rule: explanations are still stated as sets of heads found by contrast with HX1017.

#### Uncertainties

- Step 91 is development items, one seed. The never-used confirmation of "the law carries it" is owed.
- That a per-head, per-width law table is on file is my inference from one line of `plan.md`; I did not open the table.
- The two-sided memory function is my hypothesis and may not order the arms; step 0 is there to find that out for nothing.
- Compensation shifts a as well (21:00), so the compensated law table must be measured, not composed.
- I do not know why published Weyl dither and stochastic rounding were dropped in E-0175; if they lost on bytes or speed, DBu should use quad dither.
- The quad dither applies to 2-bit heads only by an earlier note, so it may not cancel the law everywhere.
- I read `log.md` from 15:50, `plan.md` steps 91 and 92, the goal card, `gap.md`, `last.md` and the decisions rows. I opened no raw score tables and ran nothing. Step 92 was unread at the cutoff.

Sources:
- [Nemotron 3 Super: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning](https://arxiv.org/html/2604.12374)

## D2 (direction)
- next: Complete step 92, evaluate both Ra and Rb under the common deadline and exact reader on the original-model 8K–16K class, then derive one fixed-width DB7 correction targeting the native update law without HX1017 coefficients.
- why: The systematic update law reproduces the whole natural advantage and most of the hard-item reasoning advantage. Selecting only the natural winner could identify the stopping mechanism while missing the component that preserves reasoning.
- evidence: E-0194 r1031 step85.txt A2F minus A2u +9.9 natural to -0.8 deadline, r1062 step88.txt hard maths HX minus DB7 +11 deadline and HC minus HX +7, r1079 len91.txt mean-law gap +22.1 natural, r1081 step91d_part.txt original 8K–16K class deployed gap +17.95 [8.97,26.92] and law gap +15.38 [5.13,25.64], p42 21:44 common 122 items law gap 16 versus deployed 17.
- test: Reuse D0r, H0r, Ra and Rb texts. Measure paired natural, deadline and exact-reader effects and their factorial interaction on the 78 difficult short-class items, with the 513 easier items as control. Compare pending D0c and H0c against their deployed counterparts. Verify the implicated correction on recorded writes before one real-codec pilot against DB7v and HC.; cost: No additional generation for the natural factorial reading. Estimated 1–3 GPU-hours for targeted deadline and reader replay, then 3–6 GPU-hours for a fixed-width correction pilot if supported by the existing encoder.
- decide: If Ra or Rb recovers at least two thirds of the hard-item reasoning gap with a paired interval above zero, target that component against the native law and verify transfer. If their interaction dominates, correct the coupled operation. If compensated laws converge near exact while deployed codecs remain worse, prioritize residual error per byte. If uncertain, add paired observations only for the deciding contrast. Keep joint KV work on hold.

### D2: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Finish step 92, then test whether correcting the state’s update law can recover HX1017’s advantage on the problems where compression actually impairs reasoning.** Keep DB7’s widths fixed. Use the 78 development items that the original model finishes between 8K and 16K as the first diagnostic set.

The strongest new finding is that the project can now reproduce essentially the entire advantage of HX1017 using the **systematic distortion of each state update**, with random rounding error removed. This makes a correction derived from the update equation a credible solution. It also gives a way to determine which heads genuinely need additional bits after correction.

The remaining question is whether the same distortion explains both premature loss of useful information and delayed completion. The current experiment can answer part of that question. Its planned follow-up should distinguish the two explicitly before selecting a solution.

I would keep the joint KV investigation on hold. The user’s requirement for an explanation that produces an equally good allocation without accuracy-based selection remains unmet.

#### What changed in six hours

The previous review recommended two tests. Both were informative, and one substantially changed the direction.

| Experiment | Result | Consequence |
|---|---|---|
| Step 83, removing residual rounding error | Removing all error beyond the mean law gained 3.9 points [1.9, 6.2]. Removing it in layers 8–15 beat matched removal elsewhere by only 0.8 [−1.4, 3.0]. | There is room to improve precision, but insufficient evidence for the proposed middle-layer allocation. |
| Step 84, moving the same forgetting dose | A2F beat the shuffled intervention by 12.8 points [10.4, 15.2] at 8K and 4.3 [2.8, 5.8] at 16K. | Placement matters, although differences in native forgetting remain a competing explanation. |
| Step 85, common answer deadline | A2F’s advantage over A2u changed from +9.9 to −0.8 [−1.8, 0.2]. A2u matched HC overall. | Most of the apparent benefit of additional forgetting was timely completion. |
| Step 87, deployed HX1017 against DB7 | The natural advantage of 21.8 points fell to 3.6 [1.9, 5.5] under the deadline. | An important reasoning deficit survives the stopping intervention. |
| Step 88, separate 746-item evaluation | The advantage fell from 22.1 to 5.9 [3.8, 8.2]. A2u trailed HC by 1.61 [−3.49, 0.27]. | The pooled explanation replicated. The proposed remedy failed its confirmation criterion. |
| Step 91, removing residual error | HX1017’s mean law alone beat DB7’s by 22.1 points naturally and 11.7 under the deadline. | The systematic update distortion can reproduce the advantage, including a substantial part of the reasoning deficit. |

Sources are `experiments/E-0194/log.md`, r1033, r1035, r1031, r1039, r1062, r1079 and r1081, together with `step83.txt`, `step85.txt`, `step88.txt`, `len91.txt` and `step91d_part.txt` in the experiment data directory.

The prior review’s memory calculation was also completed. Matching the all-layer noise-free result required an estimated additional 1,472 tokens with A2F, equivalent to about 9.3 MB at the current KV rate. The proposed six-bit middle-layer experiment was reasonably deferred after its location prediction failed. That calculation remains an estimate of the opportunity. No equal-measured-peak improvement has been established (`log.md`, 16:57).

#### The important reversal is on hard problems

The pooled result conceals a different mechanism on hard maths.

| Step 88, 200 hard maths items | Natural accuracy by 8K | Common deadline |
|---|---:|---:|
| DB7 | 2.5% | 37.0% |
| HX1017 | 8.0% | 48.0% |
| HC, compensated HX1017 | 15.0% | 55.0% |
| A2u, compensated memory-preserving allocation | 7.0% | 49.0% |

With the deadline, HX1017’s advantage over DB7 **grows from 5.5 to 11 points**. HC gains another seven points over HX1017 at unchanged widths. A2u loses six points to HC, repeating the direction of the development result.

On five- and six-house puzzles, HX1017’s deadline advantage over DB7 is likewise 12.9 points.

These are large enough effects to justify mechanism work even with an effective stopping policy available. They also explain why the user’s objection to a head score plus a deadline was consequential. That combination leaves a substantial loss precisely where additional reasoning is valuable.

*E-0194 r1062, 19:44, `step88.txt`.*

#### What the project now knows about the cause

The most useful result arrived after the deadline experiments.

The project models one compressed state update as

\[
M'=(1+a)M+(1+b)(A-M)+(1+c)E+\epsilon,
\]

where \(A\) includes native decay and key-directed erasure, \(E\) is the incoming write leaving the queue, and \(\epsilon\) is the residual beyond the fitted mean law.

This decomposition gives three distinct ways to damage the computation. The codec can change retention of old content, distort the native decay and erasure operation, or distort the incoming write. Their effects can accumulate differently even when one-step reconstruction losses look similar.

The implementation already supports a compensated encoder target with three constants per head and no additional stored state (`experiments/E-0191/code/cmp191.py`, opening derivation).

Step 91 establishes why this decomposition deserves priority.

| State treatment, 634 development items | Natural right by 8K | Right under deadline |
|---|---:|---:|
| Exact recurrent state, W4 and KV3 | 77.0% | 93.8% |
| HX1017 deployed | 74.0% | 90.7% |
| HX1017 mean law alone | 76.3% | 92.4% |
| DB7 deployed | 52.2% | 87.1% |
| DB7 mean law alone | 54.3% | 80.8% |

The 22.1-point natural difference between the two mean laws almost exactly reproduces the deployed difference of 21.8 points. This is substantially stronger evidence than a correlation between head scores and accuracy.

There are two qualifications.

**First, the mean law alone changes answer formatting.** DB7 without residual error produces 24 valid JSON objects containing reasoning but no solution, against one for HX1017. Reading the solution table alone narrows the deadline gap from 11.7 to 6.8 points. The apparent pooled benefit of residual error therefore includes a formatting effect.

**Second, residual error still damages reasoning on difficult items.** On the 122 items where all four arms required forced completion, DB7 and HX1017 produced 52 and 69 correct answers when deployed, and 63 and 79 with their mean laws alone. Removing residual noise helped both by approximately ten answers while preserving almost the same difference between them.

This suggests a useful division of labour. Correcting the mean law could remove the disadvantage of the allocation. Reducing residual error could improve both allocations further.

*E-0194 r1081, 21:32, partner p42 recorded at 21:44, `step91d_part.txt`.*

#### The cheapest decisive test

#### 1. Use the existing factorial experiment to separate the causes

Step 92 already provides the necessary four combinations.

| Arm | Old-content coefficient \(a\) | Update coefficients \(b,c\) |
|---|---|---|
| D0r | DB7 | DB7 |
| Ra | HX1017 | DB7 |
| Rb | DB7 | HX1017 |
| H0r | HX1017 | HX1017 |

Complete the registered natural comparison. Then evaluate **both Ra and Rb under the deadline**, even if one loses the natural comparison. Start with the 78 items whose original-model generation takes 8K–16K, alongside the 513 shorter items as a control.

The reason is already visible in the stored results.

| Original-model length | DB7 | HX1017 | DB7 law alone | HX1017 law alone | Exact state |
|---|---:|---:|---:|---:|---:|
| Up to 8K, 513 items | 97.1% | 98.4% | 87.7% | 98.8% | 99.4% |
| 8K–16K, 78 items | 57.7% | 75.6% | 66.7% | 82.1% | 87.2% |

*Common deadline, `step91d_part.txt`, 21:32.*

In the second group the deployed gap is 17.95 [8.97, 26.92] points and the mean-law gap is 15.38 [5.13, 25.64]. The table-only reading leaves those differences unchanged. The 78 items are therefore unusually useful for identifying damage to reasoning without the large formatting complication found in the easier group.

Report the interaction directly:

\[
I=Y(H0r)-Y(Ra)-Y(Rb)+Y(D0r).
\]

Calculate it separately for natural completion, correct answers under the deadline and correct answers from a common exact reader. Use paired item intervals. Inspect the generated lengths, missing-solution rate and answer-opening log probabilities alongside those endpoints.

The interaction is especially important because the current rule allows a component to receive credit for recovering two thirds of the gap without establishing whether the other component has an independent or overlapping effect.

The existing plan proposes sending the winning arm to the deadline and exact reader. That risks selecting the intervention that best repairs stopping and never evaluating the intervention that restores reasoning. The additional forced continuations are the cheapest way to avoid that mistake.

#### 2. Turn the winning mechanism into a correction without HX1017

Use the result to determine the next intervention at fixed DB7 widths.

- **If Ra recovers reasoning**, test restoration of the native retention law, prioritizing heads with excess loss over their native memory. Use K56 and F16 to distinguish protection from destructive loss and added forgetting that merely encourages stopping.
- **If Rb recovers reasoning**, split decay and erasure from incoming writes. Restore \(b\) and \(c\) separately against their native targets. The existing W5S experiments make this separation necessary.
- **If their interaction dominates**, calibrate the coupled update against the native operation. A separate additive price for each coefficient would have little justification.
- **If neither restores reasoning despite improving natural completion**, move to residual error on difficult items. The equal-law comparison already suggests meaningful room there.

The native target is essential. Transplanting HX1017’s coefficients explains its advantage retrospectively. A solution must predict the correction from each head’s measured codec behaviour and native dynamics without consulting HX1017’s selected widths or benchmark grades.

Before full generation, verify the achieved coefficients on stored writes, including their signs, cross-effects, clipping, residual energy and state norms. Earlier experiments show that commanding one coefficient can move another. For example, E-0192 r25 restored the three-bit incoming write while moving the decay coefficient by 0.094.

The first real-codec comparison should be the resulting correction against ordinary compensated DB7 and HC at unchanged 7 MB. A useful initial test is the 78-item class plus the hard maths records where available. Preserve separate evaluation items for confirmation.

I estimate **about 1–3 additional GPU-hours** for the first paired deadline and reader comparison using existing texts, and roughly **3–6 GPU-hours** for a targeted real-codec pilot if the existing compensation implementation suffices. These are planning estimates from steps 85, 87 and 91. Replay throughput should be checked on one chunk.

#### Why this direction now

Over three days, the project has progressively identified which abstraction fails.

- **December 22.** Q9 roughly halved forced-window KL while losing 1.7 points to HX1017. Its asymmetric failures arose at the generation cap. This undermined local fidelity as a sufficient allocation objective (`decisions.jsonl`, 16:56).
- **December 23.** E-0191 separated state retention from update distortion. Transplanting common update speed alone into DB7 gained −1.25 points against a 9.5-point law difference on that earlier test. Compensation subsequently recovered 82% of a closing-logit deficit on W5S (r119–r120 and r157).
- **December 24.** E-0192 showed that restoring the incoming write while leaving decay weak could overshoot exact-state completion by 17.3 points. Restoring decay as well reduced completion by 25.5 points with the same incoming-write command (r27 and r37). E-0194 then demonstrated that selective forgetting could accelerate reasoning while breaking answer generation, including specific heads responsible for output-format constraints (steps 41–45 and 56–58).
- **December 25.** The deadline experiments separated voluntary completion from usable reasoning. Step 91 finally reproduced the large benchmark difference through the systematic update law itself.

The project has enough ideas and considerable experimental throughput. Its principal limitation is **selecting the next intervention using an endpoint that combines multiple causes**. Local fidelity, natural completion and pooled deadline accuracy have each been useful diagnostics. Each has also led to an explanation that required revision when the next control was added.

The current experiments provide the opportunity to fix that process. For each component of the state law, measure its effect on stopping, reasoning and answer production together before deriving a width rule. This is likely to save more time than increasing the number of simultaneous generation jobs.

#### Comparison with the alternatives

**Continuing the current course.** Step 92 is well chosen. Its 56 protected and 16 deliberately forgotten heads reflect an important correction to the earlier explanation. DB7 actually loses more old content overall than HX1017, 234 versus 200 head-equivalents (`log.md`, 20:37). The proposed reverse intervention would strengthen causal attribution. I would put the paired deadline comparison ahead of that reverse run because it can change which component deserves the reverse test.

**Strongest unmeasured alternative — spend additional precision on residual error after correcting the mean law.** This is credible given the 122 common difficult items and the step 83 all-layer ceiling. It would also connect directly to the fixed-memory objective. The cheapest observation that would move it ahead is already pending in step 91. Compare compensated DB7 and HC with their corresponding residual-free laws, D0c and H0c, on the 78-item class under the same deadline. If the two compensated laws are close to each other and to the exact state, while the real codecs remain materially worse, prioritize suppressing residual error per byte. If the compensated laws remain separated, continue the update-law work.

The existing data do not justify privileging layers 8–15 for that alternative. Nor do they establish that a wider state wins at equal peak memory.

A deadline and an answer-triggered closing policy remain useful rivals. The project’s latest prior-work check already identifies existing methods addressing those behaviours (`E-0194/log.md`, 19:12, prior k19). The strongest next opportunity arises from the project’s newly measured state-update mechanism. An additional external stopping method would leave the hard-item reasoning deficit unresolved.

#### What can be reported to the user

**The main cause has been localized, but the root solution has not yet been demonstrated.** HX1017 avoids much of the systematic state-update damage suffered by DB7. Most of its pooled early advantage appears through completion, and an important independent reasoning advantage survives on difficult problems. The project has yet to establish which component of the update produces that advantage and whether it can be corrected without borrowing the heuristic allocation.

The principal uncertainties are the one-seed mechanism experiments, the small 78-item diagnostic class, the use of fitted laws composed from uniform-width measurements, and the interaction between residual error and answer formatting. The 746-item evaluation has already informed research decisions and should be treated as replication evidence for these contrasts. The final method will need independent confirmation.

At the 21:45 cutoff, step 92 was still running and the compensated deadline arms of step 91 remained incomplete. There is no demonstrated blocker in the running experiment. I reviewed the project records, implementation and stored score tables read-only. I ran no project code and changed no files.


## The researcher's choice
{"review": "process/review/1225-2145", "time": "2026-12-25 21:49", "chosen": "both", "why": "Both name the same cause (the systematic part of the rounding, step 91) and the same gap (from cause to a rule without HX1017). D2 first because it only finishes step 92 properly: Ra and Rb both under the deadline and by the exact reader, whichever wins naturally. D1's step 0 costs no GPU and is done beside it: one frozen two-sided function of each head's measured law must order the law-only arms, then a plan from it. D1's rival (unbiased rounding at DB7's widths) is owed. Not taken from D1: withholding the reverse arm for good; it comes if the function fails.", "test": "Step 92 natural + deadline + interaction for Ra, Rb; step 94: the frozen function orders EE, H0r, H0c, D0r, D0c, Ra, Rb, K56, F16; if it does, a 7 MB plan from it (law only against H0r, real codec against HC) and DB7's widths with unbiased rounding"}
