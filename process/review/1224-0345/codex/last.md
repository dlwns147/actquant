# Research review 1223-2145 (2 of 2 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-23 21:00.
Reviewers: codex, claude (Gemini is off in kit.json: Gemini sits out).

Choose on the wake that shows it: `python3 scripts/lab.py choose 1223-2145 <D1 | D2 | both | "own: ..."> --why "..." --test "<the next decisive test>"` (one answer per review, the root decisions.jsonl). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## D1 (direction)
- next: Keep steps 15 and 16; add zero-byte law compensation in the deployed codec (outside author, ideas i2) with W5S primary: arms WX, HX, DX (target = exact law), WH (W5S with HX1017's law in layers 7-10, 15, 16) and WS (WH's constants shuffled within layer).
- why: Every result today adds a modelled error to the exact state or swaps whole plans; each forward model failed on one plan, and necessity in the deployed codec is untested. Records fit widths acting through an accidental per-head retention bias: W5S keeps most, updates slowest and fails late on good text; HX1017 wins by forgetting more in the help block; DB7 loses old content and degrades all along.
- evidence: E-0191 step 14 (W5S share lost -0.03 [-0.26, 0.15]; open maths texts 10.1 vs 29.7 %), log 19:59 (leaking heads 260 / 373 / 438; b + c -281 / -235 / -202; law 14 points too harsh on W plans), r62 step 8 (GH - Hw +11.0 [7.5, 14.75]), r48 / r56 step 5 (+12.75, +15.25; trim invalid), r61 step 5b (W5E 46.2 vs forecast 38.2), log 17:25 (GH - exact correct and finished +8.1 [3.8, 12.5]), log 19:15 (compensation kept, not run), ideas/i2/outside/answer.md, arXiv 2612.29580
- test: Free generation, 200 prompts x 2 seeds, cap 16,384: WH against deployed W5S (30.8 %) and against WS, plus the spread of WX, HX, DX; one-write check first that the law reaches its target (residual below one third); cost: about 4.5 GPU-h (0.5 fits + 5 arms x 0.8), beside steps 15 and 16
- decide: if WH closes at least 39.0 % with WH - W5S and WH - WS both off 0, or the exact-law spread falls under 5 points, then treat retention bias as a zero-byte setting, price widths by noise at a matched law and re-rank the five law-matched plans; otherwise (spread above 10 and WH fails) keep the backward chain and let step 15 choose the head blocks

### D1: the reviewer's whole analysis (read it all before choosing)

Reading is done (E-0191 plan and log to 21:46, both consults, partner p12, ideas i2, goal records); here is the review.

#### Research review 1223-2145

#### Recommendation

**Keep steps 15 and 16 running, and add the test nobody has run: change the deployed codec's per-head write law at zero bytes, with W5S as the primary case.** Every causal result today either adds something to the exact state or swaps whole plans; none removes or alters the systematic part inside a deployed plan.

The idea is already on file and was "kept for after step 11" (log 19:15): the outside author's law compensation in the transition coefficients (`ideas/i2/outside/answer.md`). Step 11 was read at 19:59, and the compensation has not been launched.

Run it with two targets, not one:

- **Target = exact law.** Each head's decay and write are pre-divided by the share that survives rounding. This asks how far apart equal-byte plans are once the accidental law is removed.
- **Target = HX1017's law in the help block (layers 7–10, 15, 16), on W5S.** This asks whether the incumbent's advantage can be handed to another plan without moving a bit.

#### Why this, now

Today's records fit one reading. It is my inference, not a result on file: plans differ by an accidental per-head retention bias, and widths set that bias as a by-product.

- **W5S fails late, on text that is fine.** Its text to 6,144 is as good to finish from as HX1017's (share lost −0.03 [−0.26, 0.15]). From the same open maths texts W5S then closes 10.1 % and HX1017 29.7 % (step 14, log 20:53).
- **W5S keeps the most and updates the slowest.** It has the fewest leaking heads (260 against HX1017 373, DB7 438) and the largest lost decay plus lost write (sum b + c −281 against −235 and −202; log 19:59).
- **More forgetting in the help block is what separates HX1017 from W5S.** Giving those layers W5S's gains costs 11.0 [7.5, 14.75] of 15.25, in gain-only arms (step 8, r62).
- **The published neighbour describes the same symptom.** 2612.29580 reports that bf16 rounding stalls decay in the slowest Gated DeltaNet heads and that runs then hit the token limit more often. I opened the arXiv page through an automated summary; it did not return the abstract verbatim.
- **DB7 is the opposite sign.** It has the most 2-bit heads losing old content at 4.3 % per write, and its text degrades all along (share lost 0.17 / 0.29 / 0.56).
- **The exact law is not the best finishing law.** Exact state plus HX1017's gain finishes and is right on 28.1 % of maths prompts against 20.0 % for exact, +8.1 [3.8, 12.5], with no rise in the wrong share (log 17:25, 18:35).

If that reading holds, it also explains three weeks of failed costs. KL, JSD and error-size costs price noise, while the plan order is set by a bias those costs do not see. W5S has the lower forced KL and finishes least.

#### The cheapest decisive test

Free generation, 200 non-benchmark prompts × 2 seeds, cap 16,384, KV 3 bit, deployed codec with RSR:

| Arm | Plan | Target law |
|---|---|---|
| WX | W5S | exact |
| WH | W5S | HX1017's in the help block, exact elsewhere |
| HX | HX1017 | exact |
| DX | DB7 | exact |
| WS | W5S | WH's constants shuffled across heads within each layer |

- **Before the full runs:** a one-write check that the measured law moves to the target, with the same threshold step 5 used (residual below one third). The 2-bit loss of old content is amplitude-dependent and levels off near 0.25, so it may not compensate; if it does not, compensate slow heads only and say so.
- **Cost:** about 0.5 GPU-h of fits plus 5 arms × 0.8 GPU-h, roughly 4.5 GPU-h of the 60 budgeted. It runs beside steps 15 and 16.
- **Freeze first:** WH passes if it closes at least 39.0 % (half of the 16.4 gap above W5S's 30.8) with the CI of WH − W5S off 0 and WH − WS off 0.

#### What each outcome changes

- **WH passes.** The incumbent's advantage is a zero-byte retention bias, not a width allocation. The width cost then prices noise at a matched law, and W5S-like plans with lower noise become candidates to beat 89.6. Re-rank the five law-matched plans by the existing forced measures before any new allocation.
- **Exact-law arms collapse to a spread under 5 points.** Same conclusion by the other route: widths only buy noise once the law is fixed.
- **Spread stays above 10 and WH does not pass.** The bias is not separable from the noise, which step 11 already hints at (the noise-free law is 14 points too harsh on the W plans). Then the backward chain is the right course, and step 15's verdict picks the head blocks.
- **WH equals WS.** A generic increase in forgetting does it, not each head's law. That is still a zero-byte method, but a cruder one, and it needs the user's word.

#### Compared with continuing

The backward chain (steps 14–16) is good work and found the most useful fact of the day. Its next move after a "later writes" verdict is to hand blocks of heads to HX1017's widths from 6,144. That swap changes noise and retention together, so it localises without separating them. The WH arm is the same swap with the bytes held fixed, which makes the block handover interpretable.

#### Strongest alternative nobody has measured

The signed first-order price of a, b, c from one backward pass on exact free texts (ideas i2, decision author). It is the only proposal that would directly give a per-head, both-signed cost. It is set aside because gradient costs need the user's word (G-52). The cheapest observation is CPU-only on existing numbers: check whether its sign agrees with step 8 (help block positive, harm block near zero). I would not buy it before WH, because WH tells whether a per-head price of the law is the right object at all.

KV key rounding at 2 bit remains unopened; the user ordered state first.

#### Progress

#### Last six hours (15:45 to 21:46)

The last chosen direction was "both": finish step 5, add a W5S gain arm, replay own texts for a trap.

- **Step 5 established sufficiency for three plans.** Gain alone in an exact state reproduces HX1017 − DB7 (+12.75 [9.25, 16.5] of 13.5) and HX1017 − W5S (+15.25 [11.5, 19.5] of 16.4). The trim half was invalid (blow-up), so necessity is not shown.
- **Step 6 found no trap.** My D1 hypothesis failed by its frozen rule in all plans (r53–r58).
- **Step 5b broke the gain account on W5E.** Forecast 38.2, measured 46.2; all four W5E pairs miss by 7–11 points.
- **Steps 7, 9, 10b replaced "shrink = forgetting".** 2-bit heads lose old content; slow heads lose a quarter to a third of the decay and of each new write, and the two nearly cancel in the gain. Both mechanisms are published (2610.15709, 2612.29580).
- **Step 11 gets the order of five plans and the wrong size.** The linear law is 14 points too harsh on W5S and W5E, and mistimes HX1017 − DB7 (partner p11).
- **Step 12: common update speed carries none of it** (−1.25 [−5.0, 2.5] of 9.5).
- **Step 13: the loss per write is not task-specific** (4 texts per kind).
- **Step 14: two different losses at one final score**, as above.
- **Step 15 lost 1.2 GPU-h** to a dither-phase mismatch in re-encoding, caught by partner p12 before anything was read; the corrected smoke (r136) is running. Step 16 outputs are written and unread.

Left open: necessity in the deployed codec, which heads, and whether anything transfers to the 634 benchmark items. All of today's verdicts are finishing on non-benchmark prompts.

#### Three days

- 12-21: protecting middle layers recovers capped histories, but the bits cannot be funded from early layers.
- 12-22: RSR lifts HX1017 from 83.8 to 89.6 at equal bytes; lower forced KL (Q9, W5S) does not give higher accuracy.
- 12-23: the gap is in what is written, not the stop probability; error renewed at each write; the write's law measured per head; two loss patterns located in time.

G-80 is still not met: no benchmark-free width cost exists, and the best accuracy-free plan is HG7 at 85.5.

#### Root cause of the stall

Testing is not the bottleneck: 136 runs in a day, frozen rules, forecasts scored, partner catches taken. The weak link is the shape of the experiments. Almost all are "add a modelled piece of the error to the exact state", and each such forward model has failed on one plan (cue odds, gain, linear law). The noise is 87–98 % of the error energy and interacts with the law, so a noise-free model will keep missing. The one experiment type that sidesteps modelling, changing the deployed codec's law and watching the plan gap, was proposed at 19:15 and queued behind localisation. The idea was found and not chosen.

A second, smaller cause: the problem is framed as "which widths", while the evidence since 17:55 says widths act through a side effect that can be set separately.

#### Uncertainties

- I ran nothing and read no raw rows; step 16 outputs and the step 15 rerun are unread by anyone.
- The retention-bias reading is post hoc and rests on gain-only arms (step 8), which have the wrong form in slow heads (step 5b).
- The compensation may blow up or fail in 2-bit heads, as trim did; the one-write check is there for that.
- Finishing by the cap is not accuracy, and maths correctness uses a makeshift grader (log 18:35).
- A target law other than the exact model's changes behaviour beyond reducing error. The outside author flagged this as needing the user; I agree it should be asked, and the exact-law arms do not depend on the answer.
- Log entries carry hand-written clock times that disagree with the run stamps by up to an hour.

## D2 (direction)
- next: Finish corrected step 15 and score steps 14–16 for correct completion. Then split the deployed W5S-to-HX1017 width exchange into promotions only and demotions only, using the same 296 open maths histories and the state or continuation side implicated by step 15.
- why: Determine whether taking bits from selected heads actively improves reasoning or merely funds protection elsewhere. This distinguishes a signed allocation cost from a conventional protection cost and directly tests the most promising result of the failed gain simulator.
- evidence: E-0191/log.md r62 18:46 helpful shrink +11.6 [7.2,16.3] correct in simulation, r61 W5E falsification, step 11 19:59 W5S error 14 points, step 14 20:53 W5S continuation recovery +19.6 [14.6,25.0] versus DB7 +4.7; E-0190/log.md r65 HG7 and HX1017 caps 8.7/8.5 but wrong finishes 5.8/1.9; E-0191/log.md 21:46 corrected phase-aware encoding under test.
- test: CPU-score saved free continuations first. If correct answers recover and step 15 is valid, compare W5S, promote-only, demote-only and HX1017 with paired sampling, prompt bootstrap, correct completion primary, closure and interaction alongside. Intermediate unequal-byte arms are diagnostic only.; cost: CPU rescoring, corrected step 15 about 2.7 GPU-h, then about 1.4–2 additional GPU-h for two continuation arms if later writes dominate.
- decide: If demotion alone improves correct completion with CI above zero and recovers at least one-third of the full positive gap, develop a signed cost and predict a fresh byte-balanced exchange; if promotion alone carries recovery, model protection of incoming information; if only their combination works, test interaction; if closure recovery gives no correctness recovery, change the target before further localisation.

### D2: the reviewer's whole analysis (read it all before choosing)

#### Test whether giving some heads fewer bits improves correctness

**Finish the corrected state-swap experiment, then separate the heads HX1017 promotes from the heads it demotes relative to W5S.** Test those two changes independently in the deployed codec, on the same unfinished W5S histories. This is the shortest route I see from today's findings to a genuinely different mixed-precision model.

The important possibility is that lowering precision on selected heads actively helps reasoning by allowing obsolete information to disappear. If so, the existing approach of finding the least damaging places to take bits from misses half the allocation problem. If the benefit instead comes entirely from the heads receiving bits, the researcher can concentrate on predicting which updates need protection.

The experiment should measure **correct completion** alongside the registered finishing endpoint. Much of the necessary evidence can be obtained from generations already purchased.

#### What changed in six hours

The previous review chose both proposed directions at 16:07. The experiments substantially changed our understanding of the problem.

| Question | Result | Consequence |
|---|---|---|
| Does systematic shrink explain the difference between plans? | Adding the measured shrink to exact state reproduced HX1017's 13.5-point finishing advantage over DB7 with +12.75 [9.25, 16.5]. It subsequently missed W5E by a large margin. | A useful causal intervention, insufficient as a general width model. |
| Are unfinished generations trapped in an unstable state? | W5S exceeded 30 times the exact norm in 30% of unfinished histories and 21% of finished histories. The registered requirement was at least 50% and below 10%. | The proposed runaway mechanism failed its primary test. |
| Does shrink determine memory lifetime? | Predicted versus measured log-decay slopes were −0.50, −0.60 and −0.67 across the three plans. | The proposed lifetime law fails even in direction. |
| Can a better model of the individual write explain the plans? | Separating old content, decay and arriving writes recovered the W5E–W5S tie, but underestimated W5S finishing by 14 points. | The decomposition is informative, yet insufficient to forecast a plan's effect. |
| Where is the damage incurred? | By token 6,144, DB7 had lost 56% [38, 75] of its finishing gap through the text it produced. W5S had lost −3% [−26, 15]. | The plans have materially different failure trajectories. |

Evidence in `experiments/E-0191/log.md`, r43/r48 at 17:55, r53–54 at 17:56, r60, r61, r66, step 11 at 19:59 and step 14 at 20:53. The corresponding result files are `results/step5_01.json`, `step7.json`, `step10b.json`, `step11.json` and `step14.json`.

The other half of the previous recommendation, removing shrink from the deployed state, never produced interpretable finishing evidence. The HX1017 arm became numerically unstable between tokens 4,096 and 6,144, and the DB7 arm was cancelled (r47, 17:02). The result establishes a stability constraint on that intervention. It leaves open whether less shrink would improve a stable codec.

**The strongest new evidence is the handover at 6,144.** Among the same 296 unfinished W5S maths histories, W5S continued to a reasoning close in 10.1% of cases and HX1017 in 29.7%, a difference of +19.6 [14.6, 25.0]. This supplies a large, paired, reproducible effect on which competing explanations can disagree. DB7's corresponding difference was only +4.7 [1.3, 8.2]. Starting with W5S is justified.

The distinction between these two plans also limits the conclusion. W5S's text remains useful to HX1017 at that point. Whether W5S carries an impaired state, makes harmful subsequent writes or both remained unresolved at the review cutoff.

#### Why this changes the research direction

The user's immediate goal is a state mixed-precision model that beats the strongest published models at equal measured memory, with KV modelling second (`CHARTER.md`, G-80/G-81). A hardware-friendly codec change is permitted under G-97.

The preceding three days contain three especially relevant results.

- **December 21.** On selected capped histories, protecting middle layers recovered 33.3 points, but funding those bits from early layers erased much of the benefit. Following the dither correction, the donor experiment attributed +41.7 [20.8, 64.6] to future writes, with the past contribution uncertain (`E-0184/log.md`, 11:06–12:08).
- **December 22.** Q9 roughly halved forced KL and scored −1.7 [−4.1, 0.6] against HX1017 on 634 fresh pairs. Every paired loss was a cap hit. On already solved Zebra grids, subsequent writes prolonged reasoning by 1,422 [1,091, 1,743] tokens, while stored state error shortened it (`E-0187/log.md`, r32, r51).
- **December 23.** Read-shaped rounding lifted HX1017 from 83.8% to 89.6%, +5.8 [3.5, 8.2], at 6,997,856 bytes per request. W5S achieved only 80.3% despite the lowest forced KL. HG7 achieved 85.5%, with essentially the same cap rate as HX1017 but 5.8% finished wrong against 1.9% (`E-0190/log.md`, r16, r50, r65).

The RSR result is a substantial advance. It still leaves the shared 3.5 MB table, throughput, independent evaluation and matched comparisons with STEP, PACE and other competitive methods outstanding. The current record does not establish G-80.

The overlooked opportunity is the **direction of the allocation change**. Earlier experiments identified costly donors. Today's evidence suggests that some donors might actually be beneficial.

Step 8 gives a concrete reason to investigate this. Within the gain-only simulation, replacing HX1017's shrink in layers 7–10, 15 and 16 with W5S's reduced finishing by 11.0 [7.5, 14.75] points and correct completion by 11.6 [7.2, 16.3]. The proposed harmful block produced zero difference. The helpful effect therefore survived the first correctness check (`E-0191/log.md`, r62, 18:46).

That evidence comes from a simulation subsequently shown to have the wrong form for some heads. It warrants a direct deployed intervention. It cannot justify a fixed layer list.

#### The cheapest decisive experiment

#### 1. Score the existing handovers for correctness immediately

Use the saved maths generations from steps 14 and 16 and the forthcoming corrected step 15. Apply the same gold-answer procedure as `E-0191/code/acc191.py`, adding a blind manual check of discordant answers where parsing is uncertain.

Report three mutually exclusive outcomes per original history.

- Finished with the correct answer.
- Finished with a wrong answer.
- Unfinished.

Keep the prompt-level bootstrap and count histories finishing before a handover using their original answers. On the 296 open histories, compare the continuations directly.

This is largely CPU work. `score14.py` and `score15.py` currently count token 248069, the end of thinking. The project already obtained the 160 maths gold answers at 18:15. Its existing matcher admits several possible final formulas and numbers, so its classifications remain approximate.

I would make this the first decision. If the 19.6-point finishing recovery yields little or no recovery in correct answers, stop treating this particular handover as the main target for width modelling. HG7 has already demonstrated how misleading finishing alone can be.

The external literature reinforces the choice of endpoint. [Wang and Zhu, *The Detection–Extraction Gap*](https://arxiv.org/abs/2604.06613), report that free continuation can recover correct answers where forced extraction fails. The existing free continuations are unusually valuable evidence here. A forced-answer probe would introduce an additional uncertainty.

#### 2. Finish the amended step 15

Continue the registered state-by-continuation-rule experiment, including its diagonal validity checks.

The first attempt was cancelled for a real dither-phase error. At 21:46 the researcher documented the cause, cancelled r129–131 without reading their outputs and introduced a phase-aware write with a stored-code check. The amended `code/brst191.py` and r136 smoke test address the identified defect. I found no recorded result of that smoke test or valid main comparison at the cutoff.

One interpretive limit remains. The corrected experiment still empties the queue and re-encodes the loaded effective state using the destination plan. Consequently, the rule effect includes the first encoding as well as subsequent writes. If a large rule effect appears, check its dependence on that initial conversion before attributing it entirely to long-term accumulation.

#### 3. Separate the two directions of the width exchange

If step 15 is valid and later writes dominate, use the same W5S prefixes and carried state for four continuation rules.

| Rule | Heads HX1017 gives more bits | Heads HX1017 gives fewer bits |
|---|---|---|
| W5S | W5S widths | W5S widths |
| Promote only | HX1017 widths | W5S widths |
| Demote only | W5S widths | HX1017 widths |
| HX1017 | HX1017 widths | HX1017 widths |

Freeze the sets from the actual width vectors before reading outcomes. Keep RSR, KV3, sampling, remaining token budget and the state-loading procedure identical. Report the actual bytes of every arm.

The first and fourth cells are already the WW and WH cells of step 15 under the appropriate conditions. The two intermediate arms are deliberately unequal-byte causal diagnostics. Neither is an eligible deployment result.

Estimate the demotion effect both on the W5S background and after promotions. Do the reciprocal calculation for promotions and report the interaction. Use correct completion as the primary research decision, with the registered closure measure alongside it.

**My proposed decision rule** is to pursue beneficial forgetting if demotion alone improves correct completion with a prompt-bootstrap interval above zero and recovers at least one-third of the full exchange's positive correct-completion difference. Check that it still helps after promotions, or identify the interaction explicitly.

- If that succeeds, develop a signed head cost. Predict which heads benefit from losing old content using the measured old-content loss and change in decay versus incoming updates. Require it to predict a new byte-balanced exchange before using it in an allocator.
- If promotions carry the recovery and demotions merely fund them, pursue a protection cost based on which incoming updates matter. Retire helpful forgetting as the central explanation.
- If only the combination works, test interactions between the two sets before investing in another additive cost.
- If the carried state dominates step 15, apply the same split to the prefix-reading plans under a common continuation rule. The causal question then concerns how the retained state was formed.

The additional two continuation arms should cost roughly 1.4–2 GPU-hours, extrapolating from the registered 2.7 GPU-hours for step 15. That estimate depends on batching and whether the corrected state dumps can be reused. The corrected main test and these diagnostics fit comfortably within a six-hour research window if the available parallel jobs and storage hold.

#### Why this beats the alternatives

**Continuing the current course** through steps 15 and 16 is worthwhile. The proposed change concerns what follows them. A search for helpful blocks of heads can identify where the deployed effect resides, but a block that simultaneously gains and loses bits leaves the central allocation question unresolved. The directional split gives a more informative first partition and uses two existing control cells.

**The strongest unmeasured alternative is that persistent old content and weakened new writes matter only through their relative strength.** Step 10b gives that explanation substantial support. In the slow class, W5S loses approximately 37% of decay and 29% of the arriving write, while its old-content coefficient is nearly zero. Moving W5S to W5E repairs both effects together in 43 early slow heads without a consequential finishing change. Their individual effects remain unmeasured (`E-0191/log.md`, r66 and 18:37).

The cheapest observation that would elevate this rival is a controlled separation of decay and incoming-write changes on those same 43 heads, using the existing linear simulator and free generation. Repair one coefficient at a time, leaving the other fixed. Large opposite effects whose sum is near zero would explain why the joint repair looked ineffective. I would buy that comparison after the deployed directional split, or immediately if the latter finds no beneficial demotion. Step 11's 14-point W5S error makes another simulator-only result a weaker first investment.

The live early-exit literature offers another practical explanation for the apparent gain. HX1017 may simply terminate earlier on already solved histories. The saved correct-versus-wrong continuation comparison is the cheapest way to determine whether the project is learning a useful allocation decision or merely changing the frequency of early answers.

#### What would make progress faster

The limiting factor is **the distance between a promising mechanism and a decision it must predict**. The project has produced several good ideas and tested them rapidly. Over the last six hours it distinguished shrink, instability, age dependence, decay, write suppression, common update speed and text damage. The difficulty is that several explanations survived because they reproduced one aggregate gap while failing on another plan, another time interval or another endpoint.

Step 11 illustrates the cost. Its HX1017–DB7 finishing difference of 9.5 points appeared reasonably close to the deployed 13.5. The timing analysis then showed an early excess of 4.7 [0.6, 9.1] points on maths and a late shortfall of 7.8 [1.2, 14.4] (`E-0191/log.md`, 20:41). Step 12 subsequently excluded common update speed as the main explanation within that simulator, with −1.25 [−5.0, 2.5] against a 9.5-point gap (r119–120, 21:19).

For the next idea cycle, require every proposed cost to predict **which direction of a finite width exchange improves correct completion, on which histories, and against which rival prediction**. Use DB7's earlier damage, W5S's late recoverability, W5E's near tie and HG7's finished-wrong excess as separate checks. Reserve a new exchange for a genuine forecast.

That would turn three days of expensive generations into a reusable test of new ideas and bring the work closer to a model that can actually choose widths.


## The researcher's choice
{"review": "process/review/1223-2145", "time": "2026-12-23 21:50", "chosen": "both", "why": "D2 first: correctness of the saved handovers costs no GPU and decides whether finishing is the right target; then step 15; if later writes dominate, the W5S -> HX1017 exchange split into promotions and demotions on the same texts tells a signed cost from a protection cost. D1 beside it: every forward model failed on one plan and necessity in the deployed codec was never tested; law compensation to the EXACT law (WX, HX, DX) needs no user word. D1's WH / WS arms (HX1017's law in a fixed layer block) wait: a hand-picked layer list and a target other than the exact model need the user.", "test": "acc of steps 14 / 16 handovers (CPU); step 15 corrected; then promote-only / demote-only from 6,144 with correct completion as the main endpoint; one-write check of the compensation before any free run"}
