# Recommendation

**Find out whether HX1017 preserves progress on difficult puzzles better than the new allocation, before trying to reproduce its faster stopping.** Finish step 66, but make the next causal experiment depend on correctness during reasoning.

The project has reached an important milestone. A plan constructed without benchmark accuracy matches the deployed heuristic on previously unused items. What remains unexplained is why the heuristic performs better when both receive the same write correction. The latest evidence locates that remaining difference much more narrowly than the current experiment does.

The cheapest next observation costs no GPU time. Join the saved answers at 4,096 tokens to the final answers by puzzle, separately for five- and six-house puzzles. Count how often each plan:

- Already produces the correct table and subsequently loses it.
- Cannot produce the correct table yet and subsequently acquires it.
- Produces the correct table early but runs into the generation limit.

Then intervene on the part of the trajectory where the difference appears. That gives the project a causal question whose answer can change the allocation rule.

## What changed in six hours

### The previous review's chosen experiment established when the switch helps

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

### Independent confirmation succeeded against the deployed heuristic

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

### The strongest new observation concerns the difference between progress and stopping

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

## Why the preceding three days matter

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

## Where progress is being lost

I see little evidence of a shortage of ideas or slow execution this window. The researcher completed the missing control, a second seed, independent confirmation, and multiple discriminating interventions in six hours.

The main loss is **choosing the next mechanism from the largest behavioral difference without first checking whether that difference accounts for the remaining accuracy loss**.

Step 66 illustrates the risk. It asks whether replacing F1's mean retention law with HX1017's in layers 8–15 restores early stopping. It has a sensible reproduction gate and a complementary layer control. The working hypothesis is grounded in an appreciable difference, 83 versus 34 heads losing over half their old content in those layers.

But the endpoint is stopping at 4,096. Step 65 subsequently showed that the largest difference at exactly that endpoint occurs on 101 puzzles for which SW can already produce every correct answer. The experiment can validly explain speed. A successful result alone would provide little justification for changing widths to improve accuracy.

There is also precedent for caution with mean-law experiments. For DB7's two-bit heads, the real codec lagged the corresponding mean-law intervention by 8.5 completion points [4.8, 12.5]. The distinction between deterministic retention and the residual write error has already mattered.

`E-0194/plan.md`, step 66. `E-0194/log.md`, 02:06–03:41. `E-0192/log.md`, r45.

At the review cutoff HU, FU and FUm had completed. The last FUr part was assigned to r861. I found no scored step 66 verdict. The recorded r860 termination was deliberate after its first three parts were retrieved. There is no established blocker.

## The next six hours

### 1. Recover the missing correctness transitions immediately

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

### 2. Buy one intermediate observation on the difficult puzzles

On the development five- and six-house puzzles, elicit tables at 8,192 tokens from both natural trajectories with the **same answer allocation and opening**. Retain natural results for already finished items. Use A2 for both as the common reader and check the intervention on naturally correct HC histories.

The timing comes directly from `size67.py`. At 8,192 the large-puzzle stopping deficit remains 9.1 points on development and 15.9 on the new items. By 12,288 the curves approach one another. There is meaningful reasoning left to observe at 8,192.

Record table accuracy, wrong-cell counts, cap outcomes, and the probability of closing on those histories. Repeat a small sample of apparent correctness reversals with another answer seed to estimate how much the reader itself varies.

This last control has independent support. Nguyen et al.'s [Early Stopping in Large Reasoning Models](https://arxiv.org/abs/2611.00166) reports correctness reversals exceeding a fitted decoding-noise baseline in selected settings and continued reasoning after forced termination. That makes the trajectory question worth asking here. Their result does not establish the same behavior in this codec.

### 3. Let the outcome choose the intervention

- **If SW disproportionately loses previously obtainable answers**, replay common F1 histories from the checkpoint with the real codec and fixed widths. Change only the old-content retention term in the band identified by step 66, with the complementary band as control. Measure subsequent table correctness and final accuracy as well as stopping. This tests whether selective retention protects usable deductions.
- **If SW mainly acquires correct answers later**, move the same intervention earlier, before the observed deficit develops. A late stopping repair has little prospect of correcting a deficit already present at the checkpoint.
- **If the difference is predominantly correct-to-cut**, test a common forced answer on exactly that trajectory distribution. Give HC the identical rule. The relevant comparison is whether the remaining advantage survives a simple remedy available to both.
- **If no reproducible difference survives**, stop pursuing the narrow layer explanation for accuracy. Report the successful construction and the uncertainty against HC. Spend the remaining effort establishing the actual peak memory of the carried switch.

A positive step 66 result should determine which intervention to try first. A failed reproduction gate redirects the experiment to the real codec's residual error. Neither outcome warrants another allocation search on its own.

I estimate zero GPU-hours for the first analysis and roughly 1–3 GPU-hours for the intermediate checkpoint and reader controls, based on r854–r856. A targeted continuation experiment should fit within another few GPU-hours if restricted to the relevant development histories. These are planning estimates. The number of eligible histories and replay throughput remain uncertain.

## Strongest alternative

**A single retention-oriented static allocation with a common answer deadline** could make switching unnecessary. This is now a serious rival because the last review's comparison showed equal puzzle accuracy and because forcing an answer removed most of the development MATH difference.

The project's own literature check already classified this combination as prior art and a required rival (`E-0194/prior/k15/decision.md`, 23:48). The mechanism of interest is whether the best allocation changes once the generator has a deadline.

The cheapest observation that could change my recommendation is static A2 with compensation on the 200 harder MATH items, scored both naturally and with the same forced box used in r848. The existing SW and HC answers supply both references. Freeze A2 and the stopping rule before running. Treat this as a follow-up on a now-examined set.

If static A2 remains competitive with SW and HC under that deadline, its one-store simplicity becomes compelling, and the next substantial comparison should include the published retention allocation and GGA+PW under the same condition. If it loses materially even with the deadline, the phase-dependent allocation has a stronger justification. No amount of development-set recovery on the original 88 questions settles that question.

I rank the difficult-puzzle analysis first because it is cheaper, addresses the remaining equal-compensation discrepancy directly, and distinguishes mechanisms that imply opposite design decisions. The static deadline comparison can proceed alongside it if resources permit.

## Assessment against the goal

The project can now give the user an affirmative answer about whether the identified mechanisms have produced a useful solution. It can also explain precisely what remains unresolved.

The independent construction matches deployed HX1017 under the frozen criterion. The evidence for weak-update correction, beneficial forgetting during reasoning, and protection during answering is substantial. Equal-compensation placement, actual switch peak memory, and the advantage over published allocations given the same deadline remain open.

The next advance should be a rule for deciding **when retaining content is worth its bytes because it changes the obtainable answer**. That would carry directly into the eventual shrinking state/KV problem. An explanation of early stopping alone would leave that decision unresolved.

```review
direction: {next: "Join step 65 checkpoint correctness to step 62 final outcomes by puzzle size, then elicit both plans through the same answer allocation at 8,192 tokens on difficult development puzzles. Use step 66 to choose a fixed-width retention intervention only where accuracy diverges.", why: "The independently constructed switch matches deployed HX1017, but HC retains an equal-compensation advantage. The large early stopping difference occurs mostly on already answerable puzzles, while the remaining accuracy deficit concentrates on five- and six-house puzzles.", evidence: "E-0194/log.md r800 SW 92.35 vs HC 93.6; r853 SW minus HX +0.54 [-1.34,2.41], minus HC -1.74 [-3.89,0.40]; r856 HC alone closed on 101 puzzles and SW yielded 101 correct tables, both still thinking 148 vs 133 correct then 176 vs 171 finally; size67.py at 03:07 large-puzzle SW deficit 4.7 [0.8,8.7].", test: "Decompose paired checkpoint-to-final correctness into gains, losses and cuts using saved grades. Check the divergence at 8,192 with a common A2 reader and repeated-answer controls. Intervene on retention before or after the divergence at fixed widths, using the complementary layer band as control.", cost: "Zero GPU-hours for saved grades, estimated 1-3 GPU-hours for the common checkpoint and controls, then a few GPU-hours for targeted continuation if warranted.", decide: "If SW loses obtainable answers, test retention after acquisition. If it acquires them later, intervene earlier. If correct-to-cut dominates, compare a common forced answer. If no reproducible correctness deficit remains, stop the layer search, report the construction with its limits and verify one-store peak memory."}
blockers: []
```