# Test whether giving some heads fewer bits improves correctness

**Finish the corrected state-swap experiment, then separate the heads HX1017 promotes from the heads it demotes relative to W5S.** Test those two changes independently in the deployed codec, on the same unfinished W5S histories. This is the shortest route I see from today's findings to a genuinely different mixed-precision model.

The important possibility is that lowering precision on selected heads actively helps reasoning by allowing obsolete information to disappear. If so, the existing approach of finding the least damaging places to take bits from misses half the allocation problem. If the benefit instead comes entirely from the heads receiving bits, the researcher can concentrate on predicting which updates need protection.

The experiment should measure **correct completion** alongside the registered finishing endpoint. Much of the necessary evidence can be obtained from generations already purchased.

## What changed in six hours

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

## Why this changes the research direction

The user's immediate goal is a state mixed-precision model that beats the strongest published models at equal measured memory, with KV modelling second (`CHARTER.md`, G-80/G-81). A hardware-friendly codec change is permitted under G-97.

The preceding three days contain three especially relevant results.

- **December 21.** On selected capped histories, protecting middle layers recovered 33.3 points, but funding those bits from early layers erased much of the benefit. Following the dither correction, the donor experiment attributed +41.7 [20.8, 64.6] to future writes, with the past contribution uncertain (`E-0184/log.md`, 11:06–12:08).
- **December 22.** Q9 roughly halved forced KL and scored −1.7 [−4.1, 0.6] against HX1017 on 634 fresh pairs. Every paired loss was a cap hit. On already solved Zebra grids, subsequent writes prolonged reasoning by 1,422 [1,091, 1,743] tokens, while stored state error shortened it (`E-0187/log.md`, r32, r51).
- **December 23.** Read-shaped rounding lifted HX1017 from 83.8% to 89.6%, +5.8 [3.5, 8.2], at 6,997,856 bytes per request. W5S achieved only 80.3% despite the lowest forced KL. HG7 achieved 85.5%, with essentially the same cap rate as HX1017 but 5.8% finished wrong against 1.9% (`E-0190/log.md`, r16, r50, r65).

The RSR result is a substantial advance. It still leaves the shared 3.5 MB table, throughput, independent evaluation and matched comparisons with STEP, PACE and other competitive methods outstanding. The current record does not establish G-80.

The overlooked opportunity is the **direction of the allocation change**. Earlier experiments identified costly donors. Today's evidence suggests that some donors might actually be beneficial.

Step 8 gives a concrete reason to investigate this. Within the gain-only simulation, replacing HX1017's shrink in layers 7–10, 15 and 16 with W5S's reduced finishing by 11.0 [7.5, 14.75] points and correct completion by 11.6 [7.2, 16.3]. The proposed harmful block produced zero difference. The helpful effect therefore survived the first correctness check (`E-0191/log.md`, r62, 18:46).

That evidence comes from a simulation subsequently shown to have the wrong form for some heads. It warrants a direct deployed intervention. It cannot justify a fixed layer list.

## The cheapest decisive experiment

### 1. Score the existing handovers for correctness immediately

Use the saved maths generations from steps 14 and 16 and the forthcoming corrected step 15. Apply the same gold-answer procedure as `E-0191/code/acc191.py`, adding a blind manual check of discordant answers where parsing is uncertain.

Report three mutually exclusive outcomes per original history.

- Finished with the correct answer.
- Finished with a wrong answer.
- Unfinished.

Keep the prompt-level bootstrap and count histories finishing before a handover using their original answers. On the 296 open histories, compare the continuations directly.

This is largely CPU work. `score14.py` and `score15.py` currently count token 248069, the end of thinking. The project already obtained the 160 maths gold answers at 18:15. Its existing matcher admits several possible final formulas and numbers, so its classifications remain approximate.

I would make this the first decision. If the 19.6-point finishing recovery yields little or no recovery in correct answers, stop treating this particular handover as the main target for width modelling. HG7 has already demonstrated how misleading finishing alone can be.

The external literature reinforces the choice of endpoint. [Wang and Zhu, *The Detection–Extraction Gap*](https://arxiv.org/abs/2604.06613), report that free continuation can recover correct answers where forced extraction fails. The existing free continuations are unusually valuable evidence here. A forced-answer probe would introduce an additional uncertainty.

### 2. Finish the amended step 15

Continue the registered state-by-continuation-rule experiment, including its diagonal validity checks.

The first attempt was cancelled for a real dither-phase error. At 21:46 the researcher documented the cause, cancelled r129–131 without reading their outputs and introduced a phase-aware write with a stored-code check. The amended `code/brst191.py` and r136 smoke test address the identified defect. I found no recorded result of that smoke test or valid main comparison at the cutoff.

One interpretive limit remains. The corrected experiment still empties the queue and re-encodes the loaded effective state using the destination plan. Consequently, the rule effect includes the first encoding as well as subsequent writes. If a large rule effect appears, check its dependence on that initial conversion before attributing it entirely to long-term accumulation.

### 3. Separate the two directions of the width exchange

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

## Why this beats the alternatives

**Continuing the current course** through steps 15 and 16 is worthwhile. The proposed change concerns what follows them. A search for helpful blocks of heads can identify where the deployed effect resides, but a block that simultaneously gains and loses bits leaves the central allocation question unresolved. The directional split gives a more informative first partition and uses two existing control cells.

**The strongest unmeasured alternative is that persistent old content and weakened new writes matter only through their relative strength.** Step 10b gives that explanation substantial support. In the slow class, W5S loses approximately 37% of decay and 29% of the arriving write, while its old-content coefficient is nearly zero. Moving W5S to W5E repairs both effects together in 43 early slow heads without a consequential finishing change. Their individual effects remain unmeasured (`E-0191/log.md`, r66 and 18:37).

The cheapest observation that would elevate this rival is a controlled separation of decay and incoming-write changes on those same 43 heads, using the existing linear simulator and free generation. Repair one coefficient at a time, leaving the other fixed. Large opposite effects whose sum is near zero would explain why the joint repair looked ineffective. I would buy that comparison after the deployed directional split, or immediately if the latter finds no beneficial demotion. Step 11's 14-point W5S error makes another simulator-only result a weaker first investment.

The live early-exit literature offers another practical explanation for the apparent gain. HX1017 may simply terminate earlier on already solved histories. The saved correct-versus-wrong continuation comparison is the cheapest way to determine whether the project is learning a useful allocation decision or merely changing the frequency of early answers.

## What would make progress faster

The limiting factor is **the distance between a promising mechanism and a decision it must predict**. The project has produced several good ideas and tested them rapidly. Over the last six hours it distinguished shrink, instability, age dependence, decay, write suppression, common update speed and text damage. The difficulty is that several explanations survived because they reproduced one aggregate gap while failing on another plan, another time interval or another endpoint.

Step 11 illustrates the cost. Its HX1017–DB7 finishing difference of 9.5 points appeared reasonably close to the deployed 13.5. The timing analysis then showed an early excess of 4.7 [0.6, 9.1] points on maths and a late shortfall of 7.8 [1.2, 14.4] (`E-0191/log.md`, 20:41). Step 12 subsequently excluded common update speed as the main explanation within that simulator, with −1.25 [−5.0, 2.5] against a 9.5-point gap (r119–120, 21:19).

For the next idea cycle, require every proposed cost to predict **which direction of a finite width exchange improves correct completion, on which histories, and against which rival prediction**. Use DB7's earlier damage, W5S's late recoverability, W5E's near tie and HG7's finished-wrong excess as separate checks. Reserve a new exchange for a genuine forecast.

That would turn three days of expensive generations into a reusable test of new ideas and bring the work closer to a model that can actually choose widths.

```review
direction: {next: "Finish corrected step 15 and score steps 14–16 for correct completion. Then split the deployed W5S-to-HX1017 width exchange into promotions only and demotions only, using the same 296 open maths histories and the state or continuation side implicated by step 15.", why: "Determine whether taking bits from selected heads actively improves reasoning or merely funds protection elsewhere. This distinguishes a signed allocation cost from a conventional protection cost and directly tests the most promising result of the failed gain simulator.", evidence: "E-0191/log.md r62 18:46 helpful shrink +11.6 [7.2,16.3] correct in simulation, r61 W5E falsification, step 11 19:59 W5S error 14 points, step 14 20:53 W5S continuation recovery +19.6 [14.6,25.0] versus DB7 +4.7; E-0190/log.md r65 HG7 and HX1017 caps 8.7/8.5 but wrong finishes 5.8/1.9; E-0191/log.md 21:46 corrected phase-aware encoding under test.", test: "CPU-score saved free continuations first. If correct answers recover and step 15 is valid, compare W5S, promote-only, demote-only and HX1017 with paired sampling, prompt bootstrap, correct completion primary, closure and interaction alongside. Intermediate unequal-byte arms are diagnostic only.", cost: "CPU rescoring, corrected step 15 about 2.7 GPU-h, then about 1.4–2 additional GPU-h for two continuation arms if later writes dominate.", decide: "If demotion alone improves correct completion with CI above zero and recovers at least one-third of the full positive gap, develop a signed cost and predict a fresh byte-balanced exchange; if promotion alone carries recovery, model protection of incoming information; if only their combination works, test interaction; if closure recovery gives no correctness recovery, change the target before further localisation."}
blockers: []
```