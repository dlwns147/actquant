# Make the explanation of HX1017 produce a solution

**Finish C9/D9, then test whether deliberately restoring the beneficial forgetting in a weaker 7 MB plan recovers HX1017’s advantage without changing a single bit allocation.** Do this before treating the remaining accuracy gap between exact and compressed state as the opportunity for dynamic allocation.

The last six hours have produced a credible explanation of why HX1017 helps the model finish. They have also exposed a second mechanism that the proposed solution needs to address. Some heads benefit from forgetting old information. Others suffer substantially from inaccurate new writes. Low precision changes both at once.

The strongest next idea is to **control how long information survives independently of how accurately it is stored**. The project has enough evidence to test that idea directly, and the user explicitly asked for the solution at 09:32 (`process/goal_sources.md`).

The eventual goal remains a dynamically shrinking state and KV cache under a fixed measured peak. The user's 04:04–04:05 instructions put explaining the heuristic state allocation first. I would keep E-0193 on hold.

## What changed in six hours

### The previous review's tests settled the MATH question

Both directions chosen at 03:48 were productive.

On saved KV3 trajectories, the advantage of starting with FP16 state on ZebraLogic was already secured before the proposed switch at 9,728 cached tokens. The MATH effect had the opposite sign.

| FP16 state minus 7 MB state | Correct before 9,728 | Correct after 9,728 | Total |
|---|---:|---:|---:|
| ZebraLogic | +4.8 | −1.3 | +3.5 |
| MATH | −11.4 | −5.7 | −17.0 |

These are percentage points on the original task populations, one seed (`experiments/E-0193/log.md`, 03:52).

The follow-up on 88 MATH items with three seeds was substantially more informative. Forcing a transition to the answer at 14,336 tokens reduced the KV3 versus KV2 accuracy gap from 18.9 to 4.2 points, and the FP16 versus 7 MB state gap from −13.6 to 0.0 (`E-0193-r23–25`, `step5.txt`).

E-0194 then opened the answer box immediately and examined earlier positions. At 14,336, the model could give the right answer in 95–96% of trajectories under every state plan. HX1017 and DB7 differed by 17.0 points in natural accuracy but only 0.4 [−2.3, 3.0] under that diagnostic. DB7 also reached the right answer more slowly earlier in generation (`E-0194/log.md`, steps 1b–1d, 05:15–06:15).

This establishes a large opportunity to improve natural completion on MATH. It does not establish that the model has solved ZebraLogic when it runs out of tokens. The forced-close procedure remains a diagnostic.

The identical-text, converted-state versus rebuilt-state experiment proposed in the previous review was never completed. The user's change of priority was a sound reason to defer it. The early-completion result also reduces its immediate value.

### The strongest new finding is a causal effect of forgetting

E-0194 has separated several competing explanations unusually well.

- **Which heads forget matters.** Moving the losses of old content to other heads of similar speed in the same layers eliminated the benefit. Closing fell from 58.2% to 41.0%, against 43.8% exact (`E-0194/log.md`, 05:34).
- **A small set suffices in the exact model.** Applying only the loss of old content characteristic of HX1017's distinctive 22 heads raised closing by 14.0 [10.0, 18.5] points and correct answers by 10.3 [5.2, 15.4]. Wrong finished answers also rose by 6.2 points (`E-0194-r30`).
- **The published alternative is already competitive.** Shortening the memory of the 77 slowest heads raised closing by 17.5 points and correct answers by 13.1. Neither comparison against the 22 established an advantage for the latter (`r42`).
- **Individual-head attribution was misleading.** Head (17,28) accounted for about half the predicted change on selected forced texts, yet alone raised natural closing by only 0.5 [−3.0, 3.8] points. The remaining 21 retained nearly the entire benefit. Removing (10,12) likewise left both sets effective (`r47`, `r148`, `r152`).

The experiments after 08:00 are particularly valuable. Given the same prefix through a stated answer, the 22 heads raised closing within the next 1,024 tokens by 16.5 points and the 77 by 23.9. Nearly everyone still began checking again. The gain largely came from ending after that check (`r123`).

Applying forgetting only after the stated answer retained the entire measured benefit of the 77, confirming a forecast made before that output. Applying it only before retained 93% (`r144–145`). The analogous shares for the 22 were 38% and 55% (`r142–143`).

The best current account is that information retained in recurrent state makes continued reasoning more likely even after a plausible answer is available. The timing evidence supports that account. What specific information produces this behavior remains open.

The corrected replay through 8,192 tokens strengthens the interpretation. For the 22, the estimated contribution from the state at the current position was +13.4 [9.3, 18.1] points against a total closing gain of +8.2. The earlier generated text contributed −5.2 [−12.4, 1.6] (`r156`, `step12_L22.txt`). The corresponding 77-head result was still pending at review time.

### What the three days now explain

On December 22–23, read-shaped rounding made a substantial improvement at fixed storage. HX1017 rose from 83.8% to 89.6% on 634 items at 6,997,856 bytes per request, against 92.4% exact. But the same rounding on DB7 reached only 82.0%. The remaining allocation gap was 7.6 [5.1, 10.1] points (`E-0190-r16`, `r27`).

December 23's experiments found that the rounded matrix weakens incoming updates. Correcting the write law at unchanged W5S widths raised closing from 30.8% to 42.8% and correct answers from 11.2% to 19.7% on development prompts (`E-0191-r153`). Further interventions separated the effects of old information and entering writes (`r159`, `E-0192-r37`).

The critical finding today is that DB7's failure has another component. In the 84 heads where DB7 uniquely loses old content, suppressing that loss in the idealized law recovered essentially nothing. Making those heads nearly exact in the real codec recovered 7.5 [3.2, 11.5] points of closing and 6.2 [1.9, 10.7] points of correct answers. Making the other 407 two-bit heads nearly exact recovered another 6.2 points of closing (`E-0194-r6`, `r22`, `r25`).

That makes the remaining explanation more interesting. HX1017 may succeed because it buys both a useful change in memory duration and protection from damaging write errors. A rule that predicts stopping alone could reproduce one benefit while sacrificing the other.

## Where the research is stalled

**The weak link is transfer from an idealized intervention to an actual allocation decision.** The experimental throughput and supply of causal ideas are now good.

The signed calculation in step 9e predicts the forced closing change on random texts reasonably well. Predicted versus measured gains were 2.4 versus 2.7 points for the 22 and 7.1 versus 6.6 for the 77. It also orders HX1017, HG7, DB7 and W5S correctly (`E-0194-r134`, `step9e.txt`).

But the proposed allocation tests illustrate how easily that calculation can answer a neighboring question.

A9 versus B9 initially looked like the decisive test. The partner found that 86% of its predicted difference came from heads above two bits, where weakened writes dominate. The researcher correctly changed its interpretation and prioritized C9 versus D9 (`E-0194/log.md`, 09:27).

C9/D9 is a much better test. Both have the same width histogram and the same slow-head score of 5.97. Their predicted closing contributions from two-bit heads are +5.01 and −0.93 points, with closely matched aggregate rounding noise by depth and in the 84 heads (`step9f_plans.txt`, `r169–176`).

I would retain the frozen predictions and finish those runs. Even a successful result leaves two questions.

1. C9 and D9 change widths on 181 heads. Matching aggregate noise does not ensure that errors occur in equally consequential heads.
2. Beating D9 does not establish that the accuracy-free construction reproduces HX1017. It needs a direct comparison with HX1017 on correct answers, followed by a locked test on fresh judging items.

The earlier failure of (17,28) matters here. That head still contributes approximately 2.14 of the predicted 5.82 points separating C9 and D9. There is a credible reason for the calculation to overpredict again.

## The next decisive experiment

### Hold the allocation fixed and change only forgetting

Use the real DB7+RSR codec, its existing widths and the existing development prompts. Start with the paired prefixes used in step 13, where the effect is large and the continuation costs only 1,024 tokens.

Compare three conditions.

| Condition | Question |
|---|---|
| Unchanged DB7 | How often does the weaker plan finish from these prefixes? |
| DB7 with the measured extra loss of old content of HX1017's 22 heads | Can the proposed mechanism rescue the weaker allocation directly? |
| DB7 with the same intervention moved to matched heads, using the existing permutation design | Does the identity of the heads matter in the real codec too? |

Use the original HX1017 continuation as a reference wherever the prefix and sampler match. Verify the realized change in old-content retention, entering-write error and residual error on a short replay before interpreting the continuation. A change that substantially alters all three cannot isolate the cause.

The 22 are a retrospective diagnostic here. They are unsuitable as the ultimate selection rule because they were identified by comparing known plans.

If the targeted intervention beats the matched control and recovers a substantial part of the DB7–HX1017 closing gap, run it through natural completion on the existing development population. Measure **correct answers per attempt**, wrong finished answers and cap hits. The rise in wrong finishes in `r30` and `r42` makes that distinction consequential.

Then test the same intervention principle using heads selected by the accuracy-free calculation, against the slowest-head rule. C9/D9 supplies the independent evidence about whether that calculation can identify useful heads through widths.

A reasonable budget is approximately 0.5–1.5 GPU-hours for the prefix comparison, based on the step 13 jobs, followed by roughly 1.4 GPU-hours per new full development arm using the current half-batch runs. These are estimates, not measured costs for the new intervention.

### What each outcome changes

**Targeted forgetting rescues DB7, and C9 wins on correct answers.** There is a credible basis for a solution. Set desired retention separately from storage width. Give precision to heads whose useful writes are damaged by narrow storage. Where lower precision already supplies the desired forgetting, avoid adding it again. Test the resulting locked plan against HX1017 and the strongest simple decay control.

**Targeted forgetting rescues DB7, but C9 fails.** The mechanism is real while the allocation calculation fails to locate it reliably. Use explicit decay as the common control and redirect the allocation model toward predicting damage to new writes. Further rankings by forced closing probability would have little value.

**Targeted forgetting fails despite verified retention changes.** Prioritize the competing explanation from the 84 heads. The appropriate next intervention is to transplant HX1017's write-error behavior into those heads at DB7 widths while holding old-content retention fixed. The near-exact rescue already provides a useful upper bound on the potential gain.

**Closing improves without more correct answers.** Stop optimizing closing as an allocation objective. The method must preserve progress toward the answer as well as permit completion. The existing early-answer measurements provide the diagnostic for distinguishing those failures.

## Comparison with the current course and the strongest alternative

The decision at 09:40 to give every eventual rival explicit forgetting is correct. [Cannot Forget, Cannot Stop, Table 16](https://arxiv.org/pdf/2612.29580#page=22) already reports that shortening the slowest heads without rounding raises accuracy by 7.5 points on Qwen3.5-9B and 3.0 on Qwen3.8-27B. The improvement in the project's exact model is consistent with that prior work. A deployment claim must establish what the allocation itself adds.

I would continue the step 15 smoke tests (`E-0194-r177–178`, 09:45). I would change the priority and interpretation of the proposed full comparison of exact and 7 MB state under explicit decay.

First, its intervention differs from both the earlier S77 experiment and the published implementation. The earlier local experiment subtracts a fraction of the old matrix while leaving the eight-write queue unchanged (`E-0191/code/lin191.py`, lines 1–4). Step 15 subtracts 0.0513 from the log gate before the ordinary update (`E-0194/code/dec194.py`, lines 1–8). The paper describes scaling log decay using head-specific loss estimates and its inverse in the memory experiment ([Appendix E](https://arxiv.org/pdf/2612.29580#page=20)). These are distinguishable interventions. They need separate names and a short numerical comparison.

Second, a small exact-versus-7 MB difference under one common decay setting cannot rule out an advantage from changing precision during generation. Early and late effects can cancel. The project's own 03:52 measurements show this on ZebraLogic. A pooled two-point cutoff is especially weak when the tasks have opposite effects and 546 of 634 items are ZebraLogic.

The cheapest improvement to that comparison is to report the task-specific, paired contributions to correct answers before and after 9,728 alongside final accuracy. That requires no additional generation. If the exact and compressed plans agree both early and late, with sufficiently narrow intervals on each task, the case for spending precious early memory on state becomes much weaker.

The strongest alternative to my proposed rescue is **to treat accurate new writes as the entire useful allocation problem once a common decay rule is available**. It has unusually strong evidence from the 84-head intervention. The fixed-width rescue is the cheapest observation that could make me choose it immediately. A failure to improve natural completion despite verified, targeted forgetting would justify moving directly to that alternative.

The deferred KV results do not change this ordering. Correcting double-rounding gain recovered 11.6 [4.3, 19.1] of the 14.9 points lost by bulk narrowing on the 121 open trajectories (`E-0193/step6.txt`, `r27–29`). Much of the earlier apparent opportunity in layer ordering was therefore an implementation effect. PM-KVQ and BreadthKV remain unmeasured at the target cap, and equal measured peak memory remains outstanding.

The user asked how to make progress faster. The largest saving now comes from requiring each proposed mechanism to produce a rescue at unchanged widths before spending a full generation campaign on new allocations. The project already has the paired prefixes, causal controls, write diagnostics and a strong published rival to do that. It can learn whether a proposed solution works before building the dynamic memory engine.

```review
direction: {next: "Finish C9/D9 and test whether targeted forgetting rescues DB7 at unchanged widths in the real codec, against matched-head forgetting. Use the result to separate retention control from precision allocation.", why: "The 22-head intervention suffices in an exact model, but DB7 also suffers a large independent write-error penalty. A fixed-width rescue distinguishes the mechanisms and can turn the explanation of HX1017 into a usable solution.", evidence: "E-0194 r30 +14.0 closed and +10.3 right, r42 slowest 77 +13.1 right, r22 DB7 84-head precision rescue +6.2 right, r123 +16.5 closed on identical prefixes, r156 state +13.4 versus text -5.2, step9f_plans.txt C9/D9 predicted difference +5.82 with equal slow score.", test: "On step 13 prefixes compare unchanged DB7, DB7 with HX1017's measured extra old-content loss in the 22 heads, and the matched permutation at fixed widths. Verify realized retention and write errors. Confirm any rescue by natural correct answers, then judge the accuracy-free construction against HX1017 and slow-head forgetting.", cost: "Estimated 0.5–1.5 GPU-hours for paired prefixes, then about 1.4 GPU-hours per new full development arm. Existing C9/D9 runs continue.", decide: "If targeted forgetting beats the matched control and improves correct answers, separate decay from storage and test the locked allocation. If C9 fails despite a rescue, replace the selector. If verified forgetting cannot rescue DB7, prioritize the residual write-error mechanism in the 84 heads. If only closing improves, reject closing alone as the objective."}
blockers:
  - {claim: "Step 15 as implemented cannot establish the effect of the published decay intervention or reproduce the earlier local S77 intervention, although it can test a new common gate offset.", evidence: "E-0194/code/dec194.py:1–8 subtracts a constant 0.0513 from the log gate. E-0191/code/lin191.py:1–4 and E-0194/code/mk194m.py:5 apply -0.05 to the old matrix with the queue unchanged. arXiv 2612.29580 Appendix E describes head-dependent log-decay scaling.", fix: "Keep the smoke test, label the constant-offset arm separately, and verify the realized old-matrix and queue changes against S77 on identical writes. Implement the paper's scaling or explicitly report the deviation before claiming the published baseline."}
```