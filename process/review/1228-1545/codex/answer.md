# Test whether the joint score prices the wrong consequence of a state cut

**Keep X as the working method. Spend the next six hours finding out whether the score can predict which precision cuts delay a correct answer.** The strongest opportunity is to derive a better price for exchanging state and KV memory during generation. The evidence for another improvement to the rounding rule is considerably weaker.

Continue the running nearest-rounding experiment and the requested low-priority .70/.80 benchmarks. Give the next available research cards to a small, controlled replay of real N16 cuts before launching another full accuracy arm.

## The finding that changes the direction

The latest result is more informative than the failure of another candidate.

Arm V allows the allocator to reclaim memory from the queue of recent state writes. Its forecast favored doing so. It buys 384 additional generation tokens at every length. Its measured accuracy goes in the opposite direction as length increases.

| .50 cap | V minus X, accuracy points | At X's own deadline | From the additional tokens |
|---|---:|---:|---:|
| N4 | +3.2 [−2.5, 9.0] | −1.0 | +4.2 |
| N8 | −5.0 [−10.5, 0.5] | −7.0 | +2.0 |
| N16 | −8.2 [−13.0, −3.5] | −9.2 | +1.0 |

`experiments/E-0194/log.md`, Step 207, r3100–3101, r3105–3108, 14:02–15:41.

The first important observation is that **even at N4 there is no demonstrated improvement in answer quality at equal reach**. The second is that V's N16 loss is primarily a loss of completions. Among answers that end, V gets 98.3% right and X gets 97.0% right. Those are different subsets, so the percentages alone cannot establish the cause.

I found a further distinction in the saved results that changes the proposed experiment.

### The deficit begins at different times in the two tasks

I counted correct natural completions in the existing N16 .50 result files relative to each item's first memory-induced cut in X. The boundary follows the byte rule in `code/mk179.py:12–14` and `code/sched179.py:37–48`. These are cumulative differences over all items, including those that never finish.

| Deadline relative to X's first cut | V minus X, MATH | V minus X, ZebraLogic |
|---|---:|---:|
| Before the cut | 0.0 pp | −4.5 pp |
| +4,000 tokens | −0.5 pp | −13.0 pp |
| +6,000 tokens | −1.0 pp | −13.0 pp |
| +10,000 tokens | −11.5 pp | −11.0 pp |
| Final, each arm's own limit | −13.5 pp | −3.0 pp |

Source files `E-0194/b/results/side_q179c50{V,X}.json`, 100 items per task with two seeds each. This is a post hoc analysis. Approximate paired 95% intervals clustered by item are −21.2 to −4.8 for puzzles at +4,000 and −18.0 to −5.0 for maths at +10,000. The intermediate deadlines were exploratory.

Puzzles recover much of their earlier deficit. Maths develops its deficit late. A single average curve of damage against time since a cut could obscure both effects.

There is another reason to separate the causes. V can change the queue **at the initial eight-bit state**, before X lowers anything. Its starting option is chosen independently per head (`code/plan207.py:19–28`). Step 204 had actually predicted that dispensing with the queue at eight bits would reduce damage by 15–18% at .50. Consequently, V and X can enter the first precision cut with different state histories and generated prefixes.

The proposed long replay in `process/consults/c161/mine.md` is worthwhile. A replay starting both arms at two bits would miss this distinction. The independent answer in `c161/answer.md` improves the experiment substantially by separating queue and width changes. I would add a common-prefix intervention and task-specific completion measurements.

## What changed in six hours

The user has clarified the research question several times. The fixed per-text cap and dynamically shrinking state and KV remain the goal. The contribution must solve a problem arising in the method itself. The 11:27 instruction allows the search to move beyond write correction, the 10:46 instruction defers shared pools, and the 15:24 instruction makes the larger-cap benchmark secondary. These are the priorities I used (`process/goal_sources.md`, `RESEARCH.md`, Queue).

**The write correction has now received the requested test.** At .50, X minus O was +3.0, +2.0 and +4.0 points across the three lengths. At .60 it was +3.0, 0.0 and +1.5. The six-cell mean was +2.25 [0.00, 4.46]. No individual cell establishes a gain. The previous forecasts of +6 to +10 at .50 were substantially too optimistic (`log.md`, Steps 199/201, r3057–3062, r3067–3072, 10:02–11:44).

The previous review's chosen direction was to test that ablation, then compare the correction with a fixed fitted alternative. The first part is complete. The second remains untested. Partner p100 established that all 400 pairs diverged before the first cut, with median divergence at token 122. Step 202's proposed fixed eight-bit correction control was stopped at 10:27 on the user's explicit instruction. That was the right decision. The on/off result measures the entire correction's contribution and cannot establish a need for width-specific correction.

The derived correction also encountered a more fundamental problem. At three bits it reduced the measured write-law error substantially, yet read error rose from .076/.077 with nearest rounding to .089/.088. The table itself gave .083/.085 (`r3066`, Step 200, 10:14, with p100's qualification at 10:21). Consult c157 explains why equal attenuation of erase and write can preserve a resting point while changing the update speed. Restoring both coefficients to zero is therefore a poor standalone objective.

**The dither experiments independently expose the same weakness.** Without dither at two bits, the median lost new-token component is 32.4%, compared with 7.97% with dither, at the expense of increasing old-content loss from 0.07% to 4.45%. At three bits the dither reduced new-token loss from 13.6% to 2.15%, yet accuracy fell by 7.0 points [−12.5, −1.5]. The number of heads exceeding 1.5 times the exact norm increased from 37 to 183 (`r3084`, `r3086`, `r3102–3103`, `r3109–3111`, Steps 209–210).

That makes the current two-bit nearest-rounding test useful for simplifying the codec. Keep its original −3-point decision rule. Partner p105 has already shown why its global norm count cannot independently identify the mechanism. Only 20 of the 37 flagged heads actually reach two bits in the N4 schedule, accounting for 0.39% of two-bit head-writes. The researcher correctly withdrew the stronger interpretation before seeing the answers (`log.md`, 15:31–15:36, r3114, r3146–3147).

The main table also finished at .60 N16. X scored 68.5 against PM-KVQ's 64.8, a difference of +3.8 [−1.4, 8.9]. Neither saturated memory. As at .60 N8, the lead remains open (`r3042–3043`, 09:59).

## Why this is the right problem after three days

Three results give a stronger direction than searching for another coefficient or scheduler option.

1. **The model's response to state error can dominate the allocation.** On December 25, Step 93 reproduced 20.9 points of a 22.1-point difference using the mean state-update law alone on 746 previously unused items (`r1095`, 23:46). That is convincing evidence that the kind of recurrent error matters. The user has since set aside added forgetting, so the finding should guide diagnosis without reintroducing it as a heuristic.

2. **An apparently better damage score has already failed to earn better answers.** On December 26, Step 134's closed-loop score gained +2.2 [−0.9, 5.4] over D32. Equal weighting of windows gained another +3.3 [0.3, 6.3] over that score (`r1502`, 22:56). Earlier Step 123 also found no clear three-point opportunity for exchanging more state precision at the tested caps. These results should lower confidence in improvements judged exclusively by the existing proxy.

3. **The new joint method demonstrates useful reach, but its detailed choice of cuts remains underidentified.** The December 27 fresh puzzle result for the preceding method was encouraging, +10.5 [3.5, 18.0] at N16 (`read151c.txt`). Under the current no-added-forgetting settings, X beats PM-KVQ by 36.2, 23.5 and 13.0 points at .50. At N4 the entire advantage is reach. At N8 and N16 the gains at PM-KVQ's own deadline are +6.2 and +8.2. Fixed final widths Z already recover much of that advantage (`read179a50_XYNG.txt`, `read179b50_XYZNG.txt`, `read179c50_XYZNG.txt`, p99).

The last result is precisely why the user's concern about combining existing methods is justified. Lowering state precision makes additional tokens possible. The project has much weaker evidence that its particular score decides correctly when doing so is preferable to lowering KV.

The recent screens narrow the search further. The corrected age-dependent schedule in Step 198 saved only 0.2–1.2% forecast damage. Step 205's text-specific estimates barely improved the fixed score. Step 206's optimistic allowance for restoring precision saved at most 1.3–1.7%. The GGA comparison in `comp191.txt` had state rank correlations of .971–.991, and the 5–6% advantage at .50 was judged by the project's own price.

**The bottleneck is the objective used to select ideas.** Many variants are inexpensive to evaluate against that objective. The project has fewer independent measurements showing which errors change future generation. V is particularly valuable because it has exposed that gap experimentally.

## The cheapest decisive experiment

### 1. Use the recorded schedules before taking a GPU

Reconstruct the actual head-width and queue histories from X and V at .50 N16. Tabulate, separately for maths and puzzles, the first queue difference, first precision cut, and accumulated exposure to each `(width, queue length)` combination. Include all items at each deadline, carrying forward completed items.

This should take less than an hour of engineering and no new generation. The saved result files already support the completion analysis above. The saved schedules supply the missing exposure information.

Use the measured exposure to choose a frequent transition for the replay. A head held at two bits for 10,000 tokens is an informative test only if such exposure occurs materially in the deployed plan. The illustrative N16 schedule in `comp191.txt` still averages 5.22 state bits at token 19,833. Its mean is 3.15 only near exhaustion.

### 2. Spend at most two GPU-hours separating the mechanisms

Select held-out long traces from both tasks, including unfinished generations. Freeze the selection and the transitions before examining the new measurements. Reuse a common prefix checkpoint and identical subsequent KV actions.

| Branch | Question answered |
|---|---|
| X unchanged | Reference |
| V's initial queue policy until the first cut, then X | Does damage originate before precision changes? |
| X until the cut, then queue changes alone | Does shortening recent-write protection cause the loss? |
| X until the cut, then an earlier state-width reduction with eight writes retained | Does the same error exist in X's own precision decisions? |
| Both changes after the cut | Is the combined effect substantially different from the separate effects? |

These are diagnostic interventions. An isolated change may have different byte use. Any proposed deployment schedule must subsequently satisfy the same cap.

Measure exact whole-model incremental KL per token and the existing score's forecast on identical continuations. Stagger the cut onset so the early and late exposure measurements can be compared at the same absolute token positions. Record the probability of leaving reasoning and producing the final answer, alongside the ordinary next-token divergence. Use a small paired free-generation subset to check whether the fixed-text differences survive generation.

A pilot should determine how many shared-prefix branches fit the two-GPU-hour limit. Prefer fewer well-matched transitions over a broad underpowered matrix.

Freeze these decisions before running.

- **A material late increase also occurs with eight writes retained.** Require a paired late/early KL-rate ratio above 1.25 with uncertainty excluding one, at actual exposures. Test whether correcting the horizon changes the ranking of state and KV actions.
- **The forecast is wrong immediately, but the rate remains stable.** Measure the actual marginal cost of a finite width change against deferring it. The first-order approximation or the history inherited from previous cuts is the more promising target.
- **The effect is confined to queue changes or the initial eight-bit history.** Retain eight writes in X. Close V as evidence about its codec implementation. It would provide little basis for changing X's width price.
- **Fixed-text costs agree while free completion differs.** Investigate how state errors change the probability of leaving reasoning and finishing correctly. Use the saved time-dependent completion differences to select the relevant windows. A flat teacher-forced curve alone cannot establish feedback.
- **Intervals are wide.** Leave the mechanism open. Do not fit a new price to an inconclusive screen.

### 3. Make the new method compete with a real alternative

The strongest unmeasured alternative is already in the project's literature record. [Beyond the Calibration Window](https://arxiv.org/abs/2612.12939) derives a per-head correction for temporal contributions missed by a short calibration window. It also reports an adaptation to recurrent-state quantization. A generic claim that longer-lived heads need a horizon correction would overlap substantially with this work.

The project recognized this on December 26 at 18:52 and 21:55, and again in prior k53 on December 28 at 04:03. I found evidence of reading and discussion, but no completed comparison applying that correction to the current schedule. Step 198 tested a different idea, a width-level curve with the current width's age.

The cheapest discriminating observation is to calculate that published correction on the existing head traces and compare its predicted ordering with the exact replay above. This need not consume another generation arm.

If the published correction explains the error, adopt it as the stronger control and move on. If two heads with similar corrected importance have substantially different marginal damage depending on their **previous width and accumulated error**, there is a credible new method to develop.

For that method, estimate the additional future damage of making a particular cut now versus deferring it, conditional on the head's current error history. Compare that quantity per byte with the corresponding KV action. The technical distinction is that a previous precision cut changes the starting state for the next one. A static correction to head importance cannot necessarily capture that.

Require a changed allocation and at least 3% less **independently measured** held-out replay damage than both X and the published correction before buying a new accuracy comparison. Then use N16 .50, the same two seeds and natural answers, and report correct completions at a common deadline as well as at each method's own reach.

My forecast conditional on passing that screen is a modest +2 points over X, plausibly −1 to +5. The investigation is worthwhile because it can establish whether there is a real method contribution even if the first candidate fails.

## How to make the next six hours faster

The project generated and screened several substantive ideas this window. The blind ideas round, c157, c158 and the partner reviews produced useful corrections. The immediate opportunity is to make their strongest evidence available at the point where the next expensive experiment is chosen.

**Put one independent forecast-versus-outcome check in every candidate plan.** Step 204's held-out forecast rejected head-specific queues against a simple width-specific policy. Step 207 then appropriately changed the question to reach. Its accuracy gate nevertheless used N4's total gain, where the extra 384 tokens have their greatest relative value. By 14:02 the same-deadline estimate was already −1.0. The later runs were justified by the frozen rule and revealed an important loss. Future reach-changing candidates should have a predeclared common-deadline measure and a small long-exposure check alongside the short-cell gate. This would have brought the diagnostic question forward by roughly 1 hour 40 minutes.

**Carry the successful calibration implementation forward.** The first V calibration had not completed one of five widths after 20 minutes. Splitting widths across cards yielded results by 13:11. The first T calibration, r3099, was also stopped and replaced by the batched decoder r3102, which checked 60 calls bit for bit (`log.md`, 13:05–13:54). The repeated cause was a new calibration path using sequential work. Retain the batched, width-parallel implementation as the common entry point. There is approximately half a GPU-hour of identifiable superseded execution here, subject to actual job start times.

**Keep an independent diagnostic ready while accuracy arms run.** The 13:47 entry records idle cards with no eligible experiment ready. V's longer runs depended on its N4 result, T depended on calibration, and the W4 reference was awaiting the user's word. There is no basis to charge those cards as wasted work. The schedule-exposure analysis and common-prefix replay could have been prepared during that interval without violating any of those dependencies.

The 15:29–15:30 launches are consistent with the user's request for more throughput. The .70/.80 work was submitted at low priority, three pending copies were cancelled when moved to gs14, and the nearest-rounding experiment was launched on two cards. The cancellation records are accounted for.

I found no consequential evidence of a completed identical accuracy comparison being purchased twice during this window.

## Limits on the conclusion

The new timing analysis is exploratory and uses development items selected by the original model's completion length. The length classes differ in their contents, so the three V results alone cannot identify a causal duration effect. The X and V implementations differ in correction constants as well as queue handling. The controlled branches above are intended to resolve those uncertainties.

The cap remains a ledger measurement. V retains storage for eight queue entries even when its logical allocation shrinks, as p102 established. The charter's equal measured peak-memory requirement, fresh evaluation and model transfer remain outstanding. None of those limitations invalidates the running B ablation or the larger-cap descriptive benchmarks.

```review
direction: {next: "Keep X and finish B and the requested low-priority benchmarks. Use actual N16 schedules and common-prefix interventions to determine whether state-width cuts delay correct completion in a way the joint score misses.", why: "Queue pricing predicted gains but lost 9.2 accuracy points at X's N16 deadline. The deficit appears early in puzzles and late in maths. V also changes the initial eight-bit state, so its failure cannot yet justify a new width price.", evidence: "E-0194/log.md Steps 199–211, r3066, r3075, r3100–3101, r3105–3111, r3114; side_q179c50V.json and side_q179c50X.json at first cut +4000 tokens V-X puzzles -13.0 pp and maths -0.5 pp, at +10000 maths -11.5 pp; plan207.py:19–35; Step 198 saved only 0.2–1.2%; consult c161; prior k35 and k53, arXiv 2612.12939.", test: "Reconstruct actual exposure, then compare unchanged X, initial queue only, post-cut queue only, width only with eight writes, and both from matched checkpoints. Measure exact incremental KL and completion behavior at matched absolute positions. Compare any horizon effect against published Corrected Fisher before developing a history-dependent marginal price.", cost: "CPU analysis first, then a timed pilot and at most 2 GPU-hours for replay and a small paired free-generation check. One N16 accuracy comparison only after independent replay validation.", decide: "If width-only late damage rises materially and the published correction leaves consequential ranking errors, price cuts conditional on prior precision history and require at least 3% lower held-out exact damage before generation. If the error is immediate, test finite-cut costs. If confined to queue history, keep eight writes. If fixed-text predictions hold but free completion changes, investigate completion-sensitive pricing. Wide intervals leave the mechanism open."}
blockers: []
```