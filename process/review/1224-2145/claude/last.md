# Research review 1224-1545 (2 of 2 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-24 15:00.
Reviewers: codex, claude (Gemini is off in kit.json: Gemini sits out).

Choose on the wake that shows it: `python3 scripts/lab.py choose 1224-1545 <D1 | D2 | both | "own: ..."> --why "..." --test "<the next decisive test>" --blocker B1="<how it is resolved>"` (one answer per review, the root decisions.jsonl). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## B1 (blocker: the running step may be invalid)
- claim: Step 44's stated probability of preserving answer structure cannot be obtained by multiplying probabilities of the reference structural tokens. That calculation cannot establish the claimed structural failure probability.
- evidence: experiments/E-0194/plan.md:345 defines exp(-H_A) as the chance the structure is kept, while H_A scores only the observed structural tokens on one teacher-forced trajectory.
- fix: Retain the frozen calculation as a reference-token sensitivity proxy. Remove the probability interpretation and validate it against observed structural failures, or measure the probability mass of invalid and premature continuations at the relevant prefixes.

## D1 (direction)
- next: Finish step 43, then test whether enforcing required answer structure at unchanged F1 widths recovers the puzzle loss before constructing F2. Validate a measure of premature termination and missing required continuations on fresh structured prompts.
- why: The independent allocation already matches HX1017 on development mathematics but loses 13.7 points on puzzles. Separating missing deductions, accumulated state error and preventable output failures determines what the allocation actually needs to protect.
- evidence: E-0194 r307 recovered 15.9 MATH and 3.7 ZebraLogic points at unchanged DB7 widths. r359 gave +19.3 MATH and 0.0 ZebraLogic for compensated twins. r508–523 gave F1 48.0 closed and 24.4 right on development but 76.4 versus 90.1 on puzzles. At 15:41, 38 of 74 finished failures contained a correct solution and 36 had no recoverable solution. Step 42 KZ at 15:44 recovered 17.8 closing points in the exact-law model.
- test: On the step 43 histories compare unchanged F1, exact answer writes, exact-history replay and unchanged F1 with the required solution transition supplied. Separate malformed and omitted answers. If promising, compare F1, HX1017 and HC with the same schema constraint, original cap and official scoring. Validate the structural risk prediction on fresh prompt families before F2.; cost: Step 43 already budgeted at 1.9 GPU-hours. Estimate 0.5–1 GPU-hour for the extra paired transition diagnostic and about 2.8 GPU-hours per full benchmark arm, plus decoder implementation and overhead measurement. Step 44 has a separate 5 GPU-hour plan.
- decide: If the common decoder removes the loss, use it as a rival and focus allocation on the remaining semantic and stopping errors. If exact answer writes rescue a loss that survives the decoder, build F2 with validated continuation protection. If only exact-history replay rescues it, prioritize accumulated retention. If the deductions are absent, model progress before closing.

### D1: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Finish step 43, then test whether the state allocation needs to protect the ability to complete an answer, or whether ordinary structured decoding removes that requirement.** Make that distinction before spending the next allocation campaign on F2.

The last six hours produced a substantial advance. The project can now reproduce most of HX1017's advantage over DB7 through a causal intervention at unchanged storage, and construct a completely independent allocation that matches HX1017 on development mathematics. That allocation fails badly on puzzles for a revealing reason. It frequently fails to express the solution in the required form.

This opens a stronger research question than another search for the best combination of head scores.

**Does low-precision recurrent memory disrupt the model's ability to keep track of unfinished work?** That would explain why forgetting helps it finish thinking, why the same intervention hurts structured answers, and why a locally accurate state can still produce poor long generations. It also gives a principled reason for the desired allocation to change during generation.

The evidence supports investigating this account. It does not yet establish it.

#### What changed in six hours

#### The previous review's first direction worked

The researcher chose both directions at 09:49, starting with the fixed-width rescue of DB7. This was the most productive decision of the window.

| Intervention | Change in closing | Change in correct answers |
|---|---:|---:|
| DB7 with HX1017's additional forgetting in 22 heads | +10.2 | +9.1 |
| DB7 with the same intervention in matched control heads | −1.0 | — |
| C9 versus D9, both with compensated writes | +15.5 | +12.2 |
| Compensate C9 outside the three suspected fast heads | +13.8 | +11.9 |

Percentage points on development mathematics. `experiments/E-0194/log.md`, 11:11–12:15, steps 20, 25 and 27.

The benchmark confirmation is particularly valuable. At unchanged DB7 widths, the 22-head intervention raised MATH from 68.2% to 84.1% and ZebraLogic from 84.2% to 87.9%. It recovered about 5.4 of the original 7.6 pooled points separating DB7 and HX1017 (`E-0194-r307`, 12:17).

This is a credible causal explanation of a substantial part of HX1017's advantage. The matched control rules out the simplest explanation that extra forgetting anywhere would do.

The C9/D9 comparison adds an important qualification. With compensated writes, their benchmark difference was +19.3 [8.0, 30.7] points on MATH and **0.0 [−2.2, 2.2] on ZebraLogic** (`r359`, 13:07). The two tasks need different things from recurrent memory.

The previous review's second direction, the four-cell state × KV comparison with forgetting enabled, remains incomplete. The fixed-decay smoke passed at 10:06 (`r192`), and the intervention was correctly distinguished from the published method. Step 26 then replaced its first cell with a measured forgetting intervention. The resulting puzzle damage justified reconsidering the proposed comparison. I would continue to defer the four cells until the state question is settled.

#### There is now a substantially stronger 7 MB reference

The best measured state plan is HX1017 with compensated writes, called HC.

| Plan | Accuracy on 634 items |
|---|---:|
| DB7, compensated twice | 85.8% |
| HX1017, original | 90.1% |
| C9, compensated | 92.4% |
| FP16 state | 92.4% |
| HX1017, compensated | **93.8%** |

These use the common end rule of step 35. See `E-0194/log.md`, 13:07–13:18 and 15:29, including `r525`.

Before that decoding rule, HC reached 92.7% against 89.6% for HX1017, a gain of 3.2 [1.3, 5.0] points at unchanged state storage (12:45).

The eight-point difference between HC and equally compensated DB7 rules out the attractive shortcut that correcting writes makes allocation unimportant.

HC is now the practical reference for a proposed solution. The original HX1017 remains the right reference for explaining how the heuristic allocation worked. Those are distinct research claims.

The HC result is one benchmark seed. The additional operations, throughput and measured deployment peak remain outstanding under `CHARTER.md`, G-97 and D1.

#### The strongest new mechanism is a small change in long-lived memory

The initial interpretation of the compensation was too simple. It both restores weakened incoming writes and changes how much old content survives.

Step 38 separated these effects in the exact-state model using measured write laws. Restoring weak writes recovered 13.0 [9.2, 17.0] points of closing. Changing old-content retention recovered 24.9 [20.0, 29.8] points (`E-0194/log.md`, 14:23).

Steps 41–42 then located nearly the entire retention effect.

- Changing only 61 slow heads whose excess retention crosses zero recovered 22.8 [17.5, 28.0] points of closing and 19.4 [13.7, 25.3] points of correct answers.
- Changing the remaining heads while excluding the 63 crossing heads recovered only 2.0 [−0.8, 4.8] points of closing.
- Merely removing excess retention in the 61 heads recovered 17.8 [13.2, 22.5] points of closing. Additional forgetting contributed another 5.0 [1.5, 8.5].

`E-0194/log.md`, 15:25 and 15:44, KX, KC and KZ, including `r526–529`.

The time course is persuasive. The KX gain grew from two points by 4,096 tokens to eight by 8,192 and 23 by 16,384. The median native memory of these heads was 259 writes. A small systematic deviation that persists over that interval deserves much more weight than its absolute size per write suggests.

This is the best new insight for the eventual mathematical cost model. The meaningful quantity may be the perturbation accumulated over the lifetime of remembered information.

There is a material limitation. The cured C9 law in the exact model closed 68.2% of development answers, while the corresponding real codec closed 50.0% (`step 33`, 13:18). The mean law alone leaves an 18.2-point discrepancy. The recent finding about excess retention has yet to survive the real codec or the puzzle task. I would preserve this line of investigation, with priority below the answer-completion experiment.

#### The independent allocation exposed the missing mechanism

F1 is the most informative failure of the window.

Unlike C9 and F0, it used the complete table of 768 heads × five widths, without borrowing HX1017's width counts or available choices. It maximized the calculated benefit of forgetting subject to the byte ceiling and a bound on ordinary rounding damage.

On development mathematics, the prediction was excellent.

| Plan | Closed | Correct |
|---|---:|---:|
| HX1017 | 47.2% | 21.2% |
| F1 | 48.0% | 24.4% |
| F1 widths randomly reassigned | 27.8% | 8.4% |

`E-0194-r508–515`, 15:25–15:29.

The independent allocation passed the development equivalence rule. Random reassignment demonstrated that placement matters, although it changed both predicted damage and forgetting.

On the benchmark, F1 reached 92.0% on MATH but only 76.4% on ZebraLogic, against HX1017's 86.4% and 90.1% before the common end rule (`r516–523`, 15:40).

The important observation is the composition of the failures. Of 74 finished wrong puzzle answers examined, 38 contained a recoverable correct solution inside malformed output. The other 36 had no recoverable solution object (`E-0194/log.md`, 15:41, partner p13).

The first group establishes a delivery failure. The second group remains genuinely unresolved. The absence of a solution object gives no direct evidence that the deductions were completed.

F1 has therefore overturned the proposed two-number explanation as a sufficient allocation rule, while strengthening the case for a more interesting mechanism.

#### What the preceding three days reveal

The project has repeatedly encountered the same discrepancy at increasing levels of detail.

- **December 22.** Q9 improved the local approximation yet lengthened reasoning. In HX1017, approximately two-thirds of excess puzzle length came after the correct grid was already present. Twenty-five of 68 capped trajectories had reached it earlier (`E-0187/log.md`, step 6a, 21:15).
- **December 23.** Read-shaped rounding substantially improved the 7 MB codec, but forced KL still ranked W5S ahead of HX1017 despite their 80.3% versus 89.6% accuracies (`E-0190/log.md`, 07:41). Correcting the write law then raised W5S development accuracy from 11.2% to 19.7% (`E-0191-r153–154`, 23:28).
- **December 24, morning.** Forcing the model to express an answer at 14,336 tokens reduced the 17-point MATH difference between HX1017 and DB7 to 0.4 [−2.3, 3.0] points (`E-0194`, step 1d, 06:15).
- **December 24, afternoon.** Explicit forgetting helped mathematics while damaging puzzle output. Even restricting forgetting to thinking failed at 7 MB. Relative to HC under the common end rule, the 77 slowest heads lost 4.4 points on puzzles and the project's selected 77 lost 5.7 (`step 36`, 13:49). F1 reproduced the same conflict through allocation alone.

The dynamic KV work supplies another reason to care. At KV2, the HX1017–DB7 gap grew from 7.6 to 18.6 points, with opposite interaction signs on the two tasks (`E-0190-r67–68`, December 23, 11:36). A state score learned at one KV width cannot yet be assumed to transfer to another.

Meanwhile, correcting conversion gain recovered 11.6 of the 14.9 points lost by bulk KV narrowing on the 121 forked trajectories (`E-0193-r27–29`, December 24, 04:20). That reduced the immediate value of further KV ordering experiments.

The user's priority remains appropriate. Establish the state mechanism and derive a solution before resuming the joint search (`process/goal_sources.md`, 04:04–04:05, 10:28 and 10:47).

#### Where progress is being lost

The bottleneck is the transfer from a causal intervention to an allocation objective.

The project is generating and testing good causal ideas quickly. More than 350 additional run identifiers appeared in E-0194 during this window. Several incorrect forecasts were overturned within an hour. The partner's correction concerning the 61 slow heads is an especially good example.

The recurring weakness is that the optimization objective rewards a particular observable consequence of memory loss without representing the competing requirement that the model preserve unfinished work.

F1 is unusually strong evidence. Its predicted closing benefit was +11.3, against +3.55 for HX1017, and its predicted damage was only 2.80 against 5.38. Yet development closing was essentially equal and puzzle accuracy collapsed (`E-0194/plan.md`, step 40, 15:05; `log.md`, 15:40).

The project has already observed saturation in the useful effect of forgetting. Maximizing it beyond that point can select for an unintended behavior.

Adding another calculated penalty is reasonable only if the new quantity identifies a failure that survives a simple remedy and predicts it outside the plans used to notice it.

#### The next decisive comparison

#### 1. Finish step 43 and retain its separation of failure types

The current experiment is well chosen. On identical F1 thinking histories it compares continued F1 writes, exact writes during the answer, exact writes in layers 10–17, and an exact-state replay of the whole history (`r535–536`, `r538`).

Read the results separately for malformed answers containing solutions, omitted solutions and matched successful controls.

| Result | What it establishes | Next action |
|---|---|---|
| Exact answer writes recover most failures | New write errors during answer generation are sufficient to explain much of the loss | Measure the damage to required answer continuations |
| Only exact replay of the whole history recovers them | Accumulated state error survives into the answer | Protect the relevant memory during thinking |
| Both fail on omitted solutions | The generated history itself may lack the required deductions | Measure progress toward the grid before closing |
| Both recover malformed answers but omitted solutions remain poor | Two distinct failure mechanisms | Model and evaluate them separately |

The exact-write arms are diagnostics. Their memory requirements prevent treating them as a deployed remedy.

#### 2. Add a simple structured-decoding control at unchanged F1 widths

The strongest unmeasured alternative is that a general-purpose decoder can prevent most of the puzzle loss without changing allocation.

[XGrammar](https://arxiv.org/abs/2411.15100) provides an established implementation approach for enforcing structured generation efficiently. [Grammar-Aligned Decoding](https://arxiv.org/abs/2405.21047) also explains why restricting valid continuations can distort the generated distribution. That makes answer correctness an essential outcome alongside format validity.

First use the existing step 43 histories. For the omitted group, supply the required transition into the solution object and let the unchanged F1 codec produce the values freely. Use only the schema provided by the task. Compare with the same intervention on matched successful histories and with exact replay.

This is the cheapest observation that could change my recommendation. It asks whether the information is available when the required continuation is made explicit. The 38 recoverable answers have already supplied much of the equivalent observation for the malformed group.

If promising, apply a common schema constraint during the answer to F1, HX1017 and HC. Keep the same cap, scorer, sampler settings outside the constraint and state widths. Report the original unconstrained results alongside it. Require valid structure, complete fields and correct cells. Measure tokens, cap hits and decoding overhead.

Do not select the intervention from the benchmark losses. Use the lost histories for diagnosis and fresh structured prompts for development. The eventual comparison needs fresh judging items, as required by `CHARTER.md` §§2a–3.

#### 3. Make step 44 predict the actual failure before constructing F2

The newly frozen step 44 is close to the right direction. Its proposed calculation needs one correction.

`E-0194/plan.md:345` defines the sum of negative log probabilities of structural tokens in a reference answer and identifies its exponential with the probability of preserving the structure. That identity does not hold. Multiple different continuations can preserve the structure, and some structural decisions occur at positions absent from the reference trajectory.

For example, a model can choose different whitespace or a different valid string continuation and still produce a correct object. Conversely, it can emit an early closing brace while another required field is outstanding.

The proposed score remains usable as a reference-token sensitivity proxy. A more direct test is to measure, at the same prefixes, the probability assigned to continuations that prematurely terminate the answer, abandon a required field or break the current structure. Track the probability mass of valid alternatives separately. For long free-text fields, include opportunities to lose the pending structure before the reference closing quote.

Run the proposed exact / retention-only / real-codec comparison on the fresh structured prompts. Check whether F1's excess failure arises from its mean retention law or from the remaining codec errors.

Then require a prediction on withheld prompt families and an unseen allocation. The existing comparison between F1 and five known plans is a useful rejection test. It cannot independently validate a score designed after seeing F1's failure.

#### How the outcomes change the direction

**If ordinary structured decoding recovers the puzzle gap**, use it as a common control wherever the task specifies a schema. Preserve the independent allocation result on mathematics and investigate what remains on unconstrained multi-part prose. There is little reason to devote a large fraction of the memory budget to reproducing syntax that the decoder can enforce cheaply. The relevant comparison becomes F1 versus HC with the same decoder.

**If the gap survives structured decoding and exact answer writes recover it**, proceed with F2 using a validated measure of required-continuation damage. Compare against a simpler rule that stops increasing predicted forgetting once its useful effect saturates. F0 and S0 already gave almost identical development scores, so the additional complexity needs to earn its place (`E-0194/log.md`, 14:21–14:22).

**If only exact replay from the beginning recovers the omitted solutions**, prioritize the accumulated retention mechanism. Test whether preventing excess retention in the slow heads at unchanged real-codec widths improves mathematical completion while preserving the required deductions. The KZ result provides a strong intervention to pursue.

**If the thinking histories lack the deductions**, the most useful idea becomes a stopping policy conditional on progress. The existing December 22 grid extraction can measure when the grid becomes available. An allocation that accelerates closing before that event is harmful even if it produces perfect JSON.

#### Why this comes before the other available directions

Continuing directly with F2 is defensible, particularly because the researcher has already required a check before constructing it. The additional structured-decoding control determines whether the new penalty is solving a material memory-allocation problem. It also helps distinguish errors that occur at a required transition from those accumulated throughout the preceding text.

The 61-head intervention is the strongest competing mechanistic direction. Its effect is large and the lifetime-weighted explanation is promising. Its immediate weakness is the sizeable discrepancy between the mean-law model and the real codec, together with the lack of puzzle evidence. A successful fixed-width real-codec rescue on both tasks would move it to first priority.

The joint dynamic allocator should remain on hold. HC has changed the static reference, the state cost depends on KV width, and the apparent advantage of closing earlier can conceal unfinished answers. The eventual acceptance test still requires equal measured peak memory against the strongest fitting static plan and progressive KV alone, including the named rivals in `CHARTER.md`.

The best way to accelerate progress now is to reuse the same paired prefixes across these explanations and require every new allocation objective to predict a failure, a rescue and a competing simple control before another full benchmark campaign.

## D2 (direction)
- next: Hold F2. Run DBX = DB7 at unchanged widths + second-pass compensation + HX1017's forgetting in the 22 heads on the 634 benchmark items (end rule), with HC seed 2 and a tok/s figure; let step 43 finish. Then the owed room cell: HC state x KV 2 bit against HC x KV 3 bit, per task.
- why: Both causes are shown by interventions at fixed widths, but their joint sufficiency at DB7's widths is unmeasured; it answers the user's cause question without a new plan. Plans built by maximising the closing effect overshoot (E77, F1), and F2 at best equals uncured HX1017, which HC already beats.
- evidence: E-0194 log: step 28 r307 D22 MATH +15.9, ZebraLogic +3.7; step 31 r337 HC 92.7 vs 89.6 (+3.2 [1.3, 5.0]), FP16 92.4; step 39a DB7v 85.8 vs HC 93.8 (-8.0 [-10.4, -5.7]); step 35 D22 87.7; step 40 F0 89.0, F1 ZebraLogic 76.4 vs 90.1; F0 - S0 +0.5 [-3.0, 3.8]; step 42 KZ +17.8 [13.2, 22.5]; step 30 E77 ZebraLogic 50.5; E-0191 r155-156 collapse
- test: DBX against HC (93.8), DB7v (85.8) and D22 (87.7), paired by item, per task, realised law checked first with law194.py; cost: 2.8 GPU-h for DBX, 2.8 for HC seed 2, 2.8 for the KV 2 bit cell; under an hour of wall time at today's parallelism
- decide: if DBX is within about 2 points of HC pooled and per task then the two causes are sufficient: tell the user, choose widths by damage only, set retention by constants, and ask to lift the E-0193 hold with HC as the state arm; otherwise the third factor is noise placement (the 84 heads' write error, the 51 vs 66-67 gap), so measure that cost and do not build F2 from A

### D2: the reviewer's whole analysis (read it all before choosing)

#### Research review 1224-1545

#### Recommendation

**Do not build F2 yet. Close the root-cause question with one sufficiency test at fixed widths, then make the compensated codec the base for the real goal.**

The test is DB7 at its own widths with both measured causes put in by constants and no bytes: second-pass compensation plus HX1017's forgetting in the 22 heads. Run it on the 634 benchmark items with the end rule, and call it DBX. Every neighbour is on file; this cell is not. I found no such arm in the E-0194 plan or log.

| Arm (634 items, end rule, one seed) | Right |
|---|---|
| DB7 as deployed | 82.2 |
| DB7 + compensation (DB7v) | 85.8 |
| DB7 + 22-head forgetting (D22) | 87.7 |
| DB7 + both (DBX) | not run |
| HX1017 as deployed | 90.1 |
| HX1017 + compensation (HC) | 93.8 |
| FP16 state (before the end rule) | 92.4 |

Why this and not F2:

- **It answers the user's question directly.** An explanation is complete when transplanting the causes closes the gap. That needs no new plan, and the user asked on 12-23 and 12-24 for interventions at a fixed plan, with plan comparisons only when a causal question needs one (`process/goal_sources.md` lines 163, 172).
- **The plan-building route is chasing a proxy.** E measures closing, and maximising it overshoots:
  - E77 broke puzzle answers at 12:33 (ZebraLogic 50.5).
  - F1 broke them the same way at 15:40 (76.4, 74 answers without a parsed solution).
  - Step 44 adds a third number, A, designed around that failure and checked on essentially that one point.
- **The prize of F2 is small.** At best it equals uncured HX1017 (90.1), which HC already beats. F0, at half of F1's E, kept the puzzles (89.0). S0, built from two published quantities, tied F0 on development (+0.5 [-3.0, 3.8]).
- **The self-set bar is stricter than what the user said.** "A rule that builds an equal plan from nothing" is the researcher's reading of the 04:04 message. The user's words ask for the cause and a solution that follows from it.

Let step 43 finish; it is a cheap diagnosis and bears on changing widths at `</think>`. Hold F2 until DBX is read.

#### What each outcome changes

- **DBX within about 2 points of HC, per task too.** The two causes are sufficient. Widths then matter only through damage, and retention becomes a byte-free dial set by constants. That is a concrete design for the dynamic goal: shrink widths by a damage cost and hold the retention law by constants. Tell the user the cause is solved in this sense and ask to lift the hold on E-0193.
- **DBX well below HC (more than about 3).** A third factor lives in where the rounding noise falls, not in the mean law. The evidence already points there: the same cured law closes 66–67 on the exact state against 51 in the real codec (log 15:25), and making DB7's 84 heads near exact gave +7.5. The missing number is then a noise-placement cost, and A is not it.

Check the realised law of DBX first with `law194.py`, including whether the 61 hoarding heads cross zero at DB7's widths as they do in HC.

#### The owed follow-on

The four-cell room table chosen at 09:49 never ran; step 26 replaced only its first cell. HC now answers its state axis at KV 3 bit: HC minus FP16 state is +0.3 [-1.4, 2.1], so 7 MB state costs nothing there. The one cell that prices the 99 MB goal is HC state with KV 2 bit against HC with KV 3 bit, per task. If they agree within 2 points, nothing is left to win at 99 MB and 16K, and the goal should be re-posed at a memory where it binds. W5S cured already equals exact on development maths, so state below 7 MB is a candidate.

#### Progress

**Six hours (09:45–15:45).** About 350 runs, with frozen rules and partner corrections taken before output throughout. Throughput is not the problem.

- **First cause, real codec, benchmark.** DB7 at unchanged widths plus the 22 heads' forgetting: MATH +15.9 [6.8, 25.0], ZebraLogic +3.7 [1.3, 6.0] (step 28). The same loss in control heads: -1.0. Twin plans C9u and D9u: +3.3 [1.1, 5.5] (step 35).
- **Second cause, sharpened.** Rounding makes 61 slow heads keep old content about 3.7 % longer than the exact state. Removing only that surplus gives +17.8 [13.2, 22.5] closed (step 42). This is on the exact state with the mean law and maths-like prompts; puzzles are untested.
- **A remedy that works.** HC is the best 7 MB result and level with the FP16 state (step 31: 92.7 against 89.6, +3.2 [1.3, 5.0]). At equal compensation DB7 stays 8.0 [5.7, 10.4] below it, so placement still matters.
- **What failed.** Deliberate forgetting in the 77 slowest heads hurts puzzles at 7 MB, even when limited to the thinking (step 36, ZebraLogic -6.8). The summed-effect rule was refuted on A9/B9, C9 fell 11 short, and F1 failed.

**Three days.** 12-22: read-shaped rounding set the 7 MB record. 12-23: weak writes found and cured for W5S. 12-24: the plan ranking shown to be stopping, then two causes shown by intervention, then a cure reaching FP16.

**Last chosen direction.** D1's test ran and held (steps 16, 20, 28). D2's room table did not run. No blocker: nothing on file shows a running step invalid.

**Root cause of the stall.** Good ideas are found and tests are fast. The weak link is the finish line: "solved" was tied to an accuracy-free plan built by maximising one proxy, and each failure adds another proxy. The interventions at fixed widths have been reliable all day; the constructed plans have not.

#### Uncertainties

- HC is one seed, and its speed cost is unmeasured. A second seed and a tok/s figure belong beside DBX.
- The compensation is known in kind. I opened only the abstract of [2610.15709](https://arxiv.org/abs/2610.15709): it describes directional rounding and a low-rank buffer, not per-head constants, so how close the remedies are is unverified.
- [RTAQ 2611.37751](https://arxiv.org/abs/2611.37751), abstract only: it fixes termination experts at higher precision. Its abstract says nothing about answers ended too early, which is F1's failure.
- The 22 heads were found by comparing with HX1017. DBX tests sufficiency, not selection. If it passes, selection becomes a dose question at fixed widths, with HX1017's own dose known to be safe on puzzles.
- Removing all forgetting is not an option at 2 bits: near-full compensation of the old-content loss collapsed HX1017 (E-0191 r155–156, 13.0 closed). No "neutral" arm is proposed.
- I read the plan, the log and RESEARCH.md, not the raw score files behind today's steps. I ran nothing. Cost figures are from the plan's 8 × 0.35 GPU-h per benchmark arm.


## The researcher's choice
{"review": "process/review/1224-1545", "time": "2026-12-24 15:50", "chosen": "both", "why": "D2's DBX is the cleanest sufficiency test of the two causes at fixed widths and answers the user's question without a new plan; D1's test tells whether F1's puzzle loss is lost deductions, accumulated error or delivery. F2 held until both are read", "test": "DBX (DB7 widths + both causes by constants) against HC on 634 items, lower bound above -3; and step 43 split by failure type with the forced transition into the solution", "blockers": {"B1": "probability reading of H_A withdrawn in plan.md before any text was measured; kept only as a sensitivity that must order observed structural failures (F1, F0, HX1017, DB7, E77, S77)"}}
