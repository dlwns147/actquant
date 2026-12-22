# Recommendation

**Score the completed Q9 accuracy experiment immediately, then spend the next six hours establishing whether a head’s marginal value of an extra bit survives propagation through the model.** E-0187 has already collected almost everything needed for the first test.

The strongest new research opportunity is to separate two sources of read error mathematically and experimentally. One is generated locally by quantizing a recurrent state. The other arrives through inputs already changed by quantization elsewhere in the network. The current width model measures the former, while its validation target includes both.

This distinction could explain why the project repeatedly predicts local errors successfully yet chooses poor allocations. It also gives a specific, inexpensive way to decide whether the existing width-law investigation is salvageable.

## What changed in the last six hours

There was **no recorded research progress during the six-hour review window**. The 16:45 hourly check reports all ten open investigations idle since 06:10 (`process/check_news.txt`). The last recorded experimental interpretation was around 05:27. The project state page still describes the situation before several subsequent experiments (`RESEARCH.md`).

The important developments since the previous review happened earlier this morning.

| Investigation | New evidence | Remaining question |
|---|---|---|
| E-0187, Q9 accuracy | All nine required pairs of generation jobs finished successfully by 06:07. A combined fresh-item scorer was implemented and tested. | Does Q9 improve generated accuracy? No scored verdict is visible in the reviewed records. |
| E-0187, width model | All eight recorders and both replay jobs finished. The frozen validation gate failed specifically at two bits. | Does the discrepancy affect the marginal value of width, or mainly the absolute error level? |
| E-0188, write correction | A causal correction approached the oracle in the dense-state experiment. The bounded-state pilot finished at 05:52. | Does useful correction survive its actual storage cost? No bounded-state verdict is recorded. |

Sources: `experiments/E-0187/{log.md,jobs.jsonl}`, r13–r31; `experiments/E-0188/{log.md,jobs.jsonl}`, r5–r13.

The immediate speed problem is therefore the delay between completed experiments and decisions. The GPU work required for the next important decision has largely been paid for.

## What the previous direction established

### Q9 is ready for an accuracy verdict

The previous review’s combined-scorer issue was resolved. `E-0187/code/score187fresh.py` checks the exact 88 fresh MATH and 546 fresh Zebra pairs, including item identities, arm membership and labels. Its synthetic tests passed 37/37 (`results/test_score187fresh.log`, 04:03).

The initial kernel parity failure was investigated appropriately. In r11, independent forward passes drifted even for incumbent HX, whereas matched-input one-step replay passed for both arms. The gate was amended before accuracy output, with the change documented in `results/prereg_s2.md`, Addendum C. Both arms allocated 6,997,760 bytes of state and queue tensors per row, with Q9's separate four-byte phase counter disclosed.

The generation records show successful completion of `s2_00`, `s2_01` and `s2f_00` through `s2f_06` for both arms. The final Q9 job finished at 06:07:31 (`E-0187/jobs.jsonl`). Successful exits establish readiness to score, subject to the scorer’s completeness checks. They establish no accuracy result.

Run the frozen scorer first. Report the pooled interval, both task intervals, cap and finished-wrong decomposition, and measured throughput. The primary pool is 86% Zebra. Even a passing pooled result leaves MATH comparatively uncertain.

A Q9 win would establish a promising codec improvement at the incumbent widths. The user's G-80 width-cost objective would remain open.

### The width replay produced a more informative failure than expected

The previous direction correctly asked for within-head counterfactual measurements before choosing a width law. The researcher implemented that measurement, upgraded the allocator to exact-budget dynamic programming, and added held-out allocation regret and independent arithmetic checks.

The decisive result was r31 at 05:20.

| HX width | Local replay Q9/HX read-error ratio, T | Engine measurement, T |
|---|---:|---:|
| 2 | 1.81 | 0.94 |
| 3 | 0.69 | 0.66 |
| 4 | 0.44 | 0.46 |
| 6 | 0.20 | 0.25 |
| 8 | 0.12 | 0.13 |

The same two-bit discrepancy appeared in S, **2.37 versus 1.20**. Two bits account for 421 of 768 incumbent heads (`E-0187/results/bytes187.json`). This is consequential even though whole-population correlations passed.

The own-input arithmetic checks are unusually encouraging. HX parity had median absolute log error 0.002 and Q9 parity approximately 0.00007. Recorder determinism was exact in the reported diagnostic. Accordingly, the researcher stopped before running laws, plan selection or HXQ. That was justified.

There is now a sharper question than which decay law fits best.

## The missing mechanism

The two quantities being compared in the gate can be written directly from `E-0187/code/replay187.py:160–208`.

For arm \(a\), let \(S_a\) be its quantized state, \(F_a\) an exact shadow driven by that arm's own recorded inputs, and \(F_E\) the exact reference driven by the EX row's inputs. Use the same arm query \(q_a\) throughout. Then

\[
\begin{aligned}
u_a &= (S_a-F_a)^\top q_a,\\
v_a &= (F_a-F_E)^\top q_a,\\
D_a &= \|u_a\|^2+\|v_a\|^2+2u_a^\top v_a.
\end{aligned}
\]

The identity is exact with matched initial conditions. Any remaining initial-state difference can be measured separately.

The existing local table uses common R0 inputs. The stage-one target compares a freely evolving arm with the EX row. Consequently, three effects can change the apparent Q9/HX ratio:

- Local quantization error changes when the input trajectory changes.
- Error inherited from upstream computation contributes to the measured total.
- Local and inherited errors reinforce or cancel each other.

The r31 results do not identify which effect dominates. The near-exact parity checks make this decomposition worth doing before modifying the codec or fitting another empirical exponent.

**The important quantity for allocation is the change in damage when width changes.** A large inherited error that is nearly independent of a head's width can invalidate an absolute-error comparison while leaving the ordering of upgrades intact. Conversely, a width-dependent interaction can invalidate the allocation even when the absolute-error correlation looks excellent.

This is the distinction the next experiment should resolve.

## Cheapest decisive test

### 1. Recover the existing evidence first

Use the 16 validation histories carrying R0, EX and Q9 recordings, including 10 T and 6 S histories. Their identities are already fixed in `E-0187/results/rec_manifest.json` and `results/replay_val.txt`.

On these same histories, compute the decomposition above for HX and Q9 at incumbent widths. Report per-width and per-depth contributions, including the signed cross term, separately for all writes and writes after the first 16. Reproduce both the local and engine ratios on the identical subset before attributing the discrepancy.

The necessary Q9 inputs, boundary states and EX inputs were deliberately recorded for parity. No new generation is needed. The current replay reports aggregate squared errors and will need a small extension to retain the component sums.

### 2. Test the marginal width response

For the same recorded inputs, replay each head at two and three bits under both layouts. Compare these three estimates of the two-to-three-bit benefit:

1. The existing common-R0 local model.
2. Local error on each arm's own trajectory.
3. Own-trajectory error including the inherited component and its cross term against the EX reference.

Freeze the comparison before looking at its result. Measure how often the methods disagree on profitable byte-balanced exchanges and how much predicted improvement is lost by using the simpler estimate. Use paired history resampling and report T and S separately.

The decomposition's first purpose is diagnostic. EX-dependent quantities should become an oracle for evaluating a causal approximation, never an unacknowledged serving requirement.

### 3. Make one prospective intervention

Fixed-input replay alone cannot establish what happens when an allocation changes upstream computation. If the estimates disagree materially, choose two equal-byte packages that the local and interaction-aware models rank in opposite orders. Keep their codec, total bytes and width histogram matched. Select packages using calibration data alone, with no hand-selected layer ranges.

Run those alternatives and the incumbent on a small unused forced-history panel. Measure downstream read error and the existing forced-window diagnostic, with the predicted ordering committed beforehand. Include a case where early layers donate bits, since the earlier experiments established that donor choice matters.

This is the decisive comparison. A model that can explain the old failure but cannot predict a new intervention has not supplied an allocation principle.

**Estimated cost:** CPU scoring immediately, roughly 0.1–0.4 GPU-hours for the additional recorded replay before implementation overhead, then approximately 1–3 GPU-hours for a small forced intervention. The replay estimate is based on r21's measured 13 seconds per full history and r30–r31's actual completion times. The intervention cost is a planning estimate and should be checked with a small batch.

### Decisions

- **If marginal width choices survive the discrepancy**, retain the local model for allocation under a newly specified marginal validation test. Preserve the original failed absolute-error gate in the record. Resume the frozen width-law comparison and the independent E-0185 plan rejection test.
- **If inherited error or the cross term reverses profitable exchanges and the intervention confirms it**, develop a propagation-aware width cost. Estimate which local read perturbations create downstream damage using calibration trajectories, with a simple local-only rival and a held-out intervention test.
- **If neither model predicts the intervention**, retire this read-error family as a sufficient allocation objective. Move to direct causal measurements of answer-phase and reasoning-phase sensitivity, using the existing format-rescue evidence.

Independently, a Q9 accuracy loss should retire fixed-width Q9 under the frozen rule. The same marginal investigation remains valuable on HX. An inconclusive Q9 verdict warrants no superiority claim.

## Why this direction matters now

The preceding three days reveal a consistent pattern.

**December 19–20.** The project explored plan selectors, residual carry, new width prices and rounding. The strongest published comparison established that a good allocator using GGA's existing Eq. 8 could produce substantial gains. At 7 MB it beat native GGA+PW by 22.7 MATH points, rising to 39.0 with quad (`E-0177/report.md`, 12-20 17:12). That established the value of the allocation problem while leaving the original cost-model contribution unresolved.

The first strong warning about the research method came from E-0178. B1 predicted held-out replay exchanges with 95.3% agreement, slightly below a flat mean at 95.6%. B2 subsequently gained 6.2 MATH points on 730 confirmation items and lost 61.7 Zebra points on 546 items. Among its 593 finished-wrong Zebra outputs, 435 omitted the required solution object (`E-0178/report.md`, 20:3x and 21:27).

**December 21.** The task-specific failure reproduced in E-0183. E-0184 then showed that stopping quantization at the first answer token restored formatting on the selected failure set by 72.9 points. Repairing the starved layers recovered 67.7 points (`E-0184/results.jsonl`, 12:32). This supplies a concrete causal mechanism for one failure of allocation.

The same investigation found that funding a useful upgrade from different donors changed its effect substantially. Yet every tested price failed E-0185's frozen plan-level rejection test under the assumed exponential width law, including the future-read oracle and Fisher-weighted variant (`E-0185/log.md`, r40, 22:11).

**December 21–22.** E-0185 produced a valuable mechanistic result. Removing a small future-read component recovered most forced-window damage, and the result survived matched-energy controls and cross-scoring on unseen reads (r46 and r54). E-0187 translated that insight into a practical experiment. Q9 lowered forced KL from 0.0213 to 0.0089 in T and from 0.0189 to 0.0100 in S, while funding a separate buffer by reducing widths failed (`E-0187/log.md`, r9, 02:43).

Now r31 shows exactly where the local measurement diverges from the deployed system.

The weak link across these investigations is **the transition from a local mechanism to a prediction about an allocation intervention**. There has been considerable idea generation and increasingly good experimental engineering. Most successes have been judged within the same quantity that generated the idea. The adverse evidence arrives later, after optimizing a full plan or generating thousands of tokens.

This also affects the current proposed allocation competition. The exact optimizer on p69 reproduces the previously inferior H7 allocation to within three heads. H7 lost approximately 18 accuracy points to HX1017 (`E-0187/step3.md:95–97`). Held-out regret priced in that same currency is useful for comparing width-response approximations, but it cannot settle whether the currency itself is suitable.

## Comparison with the alternatives

| Direction | Credible benefit in six hours | Main limitation |
|---|---|---|
| Continue directly toward HXQ | Several competing laws and an exact optimizer are already implemented. | The two-bit gate failed, and the common layer valuation already prefers an inferior plan. |
| **Measure marginal width effects and propagation** | Explains the new failure using existing records and tests a genuinely different allocation prediction. | A full intervention is needed to establish transfer beyond fixed-input replay. |
| Expand E-0188 bounded correction | Could produce another hardware-friendly codec improvement if a small sidecar survives funding. | The strongest result relied on dense accumulated correction, and the bounded result remains unscored. |

E-0188 deserves a prompt reading of its completed pilot. Its rank-eight write-time QERA result recovered 0.886 and 0.847 of full correction in T and S. The 04:55 review correctly identified the dense accumulated state behind that result. The more deployment-relevant 520-byte-per-head sidecar recovered about 0.31 and 0.30 before funding (`E-0188/log.md`, 04:54–04:55; `RESEARCH.md`). The r13 bounded pilot provides an inexpensive decision on whether that branch merits expansion. I would keep it secondary until the funded comparison gives a reason to change priorities.

For the immediate research question, the existing experimental records provide a stronger discriminating test than another external method search. The project already possesses the matched trajectories needed to investigate its central unresolved assumption.

## How to make progress faster

Make every completed calibration experiment produce a decision as soon as its final required output is available. The current delay since 06:10 is longer than the entire proposed diagnostic.

For subsequent ideas, require one predicted disagreement with a strong rival on a feasible intervention before allocating a large generation run. Preserve the 16,384-token cap for actual accuracy verdicts, as the user's earlier cap-cut experiment showed substantial ranking and accuracy distortion (`process/goal_sources.md`, G-110). Save time by reducing arms and histories in the first test.

The most valuable result of the next six hours would be a demonstrated answer to whether a locally measured extra bit retains its value after the network responds. Even a negative answer would remove a major source of repeated experimentation.

```review
direction: {next: "Score the completed E-0187 fresh Q9 verdict immediately, then decompose local and inherited read error on the 16 recorded R0/EX/Q9 histories and test whether the resulting marginal width predictions survive an equal-byte intervention.", why: "The failed two-bit gate compares local error with total trajectory error. Establishing whether the discrepancy changes marginal bit values addresses the central gap between accurate replay predictions and poor allocations.", evidence: "E-0187/jobs.jsonl r13-r20 all required generation jobs complete by 06:07; process/check_news.txt idle since 06:10; E-0187/log.md r31 05:20 two-bit Q9/HX 1.81 vs 0.94 T and 2.37 vs 1.20 S, own-input parity A1 0.002 and 0.00007; results/bytes187.json 421/768 two-bit heads; E-0185 r40 no price passed; E-0178/report.md B2 +6.2 MATH and -61.7 Zebra.", test: "On the same 16 saved histories, separate local error, inherited error and their signed cross term. Compare predicted two-to-three-bit benefits under common inputs, own inputs and total error. Freeze two equal-byte packages ordered differently by the models and test them prospectively on unused forced histories.", cost: "CPU fresh scoring, estimated 0.1-0.4 GPU-h recorded replay and 1-3 GPU-h small intervention, plus implementation time. No new full-cap generation required for the diagnostic.", decide: "If marginal choices survive, resume width-law and plan rejection tests under an explicitly new marginal gate. If the interaction reverses choices and predicts the intervention, develop a propagation-aware width cost. If both fail, move to direct reasoning-phase and answer-phase causal sensitivity. Apply the frozen Q9 accuracy verdict independently."}
blockers: []
```