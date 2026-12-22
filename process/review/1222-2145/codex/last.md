# Research review 1222-1645 (2 of 2 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-22 15:00.
Reviewers: codex, claude (Gemini is off in kit.json: Gemini sits out).

Choose on the wake that shows it: `python3 scripts/lab.py choose 1222-1645 <D1 | D2 | both | "own: ..."> --why "..." --test "<the next decisive test>"` (one answer per review, the root decisions.jsonl). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## D1 (direction)
- next: Now, zero GPU: run score187fresh.py on the 634 landed fresh pairs (Q9 accuracy verdict), ana188b on E-0188 r13, and read A1_by_width / drift_Q9 / transient in val187.json. Then build plan MIX: each head takes the layout (HX PW queue or Q9 deferral; same 8x264 B) with the lower calibration-table local read error at its HX1017 width; freeze plan and forecast; run EX/HX/Q9/MIX on the forced panel T40+S15. Launch the built E-0188 step-2 A main alongside.
- why: The project has been idle since 06:10 with its decisive accuracy data unscored. Layout choice is free in bytes and needs no cross-head currency, the one thing every own price has failed on (p69 DP reproduces H7, -18 pp); the step-3 table says Q9 is locally 1.8-2.4x worse than HX on the 421 two-bit heads, so a mixed plan should beat uniform Q9, and the same run decides causally whether the failed validation gate is input drift.
- evidence: process/check_news.txt 16:45 (IDLE since 06:10); E-0187/jobs.jsonl r13-r20 rc 0, last end 1797887252 (~06:07), no stage2_fresh.json; E-0187/log.md 05:20 (G-V fail only A3 at 2 bit: table 1.81 vs measured 0.94 T, 2.37 vs 1.20 S; parity R0 0.002, Q9 7e-5), 23:36 (Q slot 264 B = PW slot, total 6,997,856 B), 04:42 (DP on p69 = H7 up to 3 heads); E-0185 r40 (all five prices fail); E-0188/jobs.jsonl r11 05:31, r13 05:52 unscored; code/val187.py:68-74 (A1 not width-stratified)
- test: Forced-window KL gain of MIX vs Q9 (and vs HX) on T40+S15 with the stage-1 frozen scorer, forecast frozen from the calibration table and checked on the held-out table first (skip GPU if predicted aggregate change < ~5 %); cost: scoring: CPU minutes; MIX: hook187 per-head mask + ~2-3 GPU-h (estimate; ~12 of 34 GPU-h left in E-0187); E-0188 A main ~1.3 GPU-h
- decide: if MIX beats Q9 in both strata then the local table governs: MIX becomes a fresh free-generation arm and the law work targets predicting each head's layout; otherwise local per-head tables are unusable for allocation: drop laws187/HXQ and model cross-head propagation first. Independently: Q9 PASS -> Q9 is the platform, then GGA+PW exact-byte control; INCONCLUSIVE -> cap/finished-wrong split, more fresh Zebra only if point >= 2 pp; LOSS -> stop KL-screened allocation work (MIX included) and study the KL-to-accuracy link.

### D1: the reviewer's whole analysis (read it all before choosing)

#### Research review 1222-1645

#### Recommendation

**Score what is already on disk first, then test per-head layout choice (HX queue vs. Q9 deferral) as the first allocation that needs no cross-head price.**

Nothing has run or been read since about 06:10 (`process/check_news.txt`, 16:45 check: "IDLE since 12-22 06:10"). Three outputs that last review's direction was waiting for are finished and unread:

| Output | Finished | State |
|---|---|---|
| E-0187 stage-2 fresh pairs: r13–r20, all 18 jobs of the 634-pair primary | rc 0, last at about 06:07 (`E-0187/jobs.jsonl`, r13 end 1797887252) | `score187fresh.py` never run; no `stage2_fresh.json`; log stops at 05:27 |
| E-0188 r13, bounded-state QERA replay | rc 0 at 05:52 (`E-0188/jobs.jsonl`) | `ana188b` not run |
| E-0188 r11, step-2 smoke A | rc 0 at 05:31 | A main (the four-arm funded sidecar test, about 1.3 GPU-h) never launched |
| E-0187 step 3 validation `val187.json` | 05:20 | Gate failed at 2-bit; "root cause to be found first"; no entry after |

#### Step 1: zero GPU, under an hour

1. **Run the frozen combined scorer on the 634 fresh pairs.** This is the Q9 accuracy verdict, the most consequential unread result in the project.
2. **Run `ana188b` on r13.**
3. **Read three fields already in `val187.json`:** `A1_by_width`, `q9_parity.*.drift_Q9_local_vs_own_input`, and `transient`. These say which side of the 2-bit ratio is off (the HX table or the Q9 table) and whether it is input drift.

On point 3, the logged numbers are in tension:

- Per-head agreement is good for both arms: median |log10| error 0.051 for HX and 0.041 for Q9 (`E-0187/log.md` 05:20).
- Yet the 2-bit class ratio is off by 1.9x (table 1.81 vs. measured 0.94 on T; 2.37 vs. 1.20 on S), and 2-bit heads are 421 of 768.
- Both can hold only if the 2-bit heads carry nearly all the per-head error and the all-head median hides it. The gate's A1 is not stratified by width (`code/val187.py:68-74`), so this is likely, but the output file is not on this filesystem and I could not check.

#### Step 2: the direction

**The idea.** HX and Q9 occupy the same 8 × 264 B per value head (`E-0187/log.md` 23:36). So the layout is a free per-head choice at exactly 6,997,856 B. Each head can take whichever layout gives it the lower local read error at its own width.

**Why this over width re-allocation (plan HXQ).** A within-head choice needs no currency between heads; HXQ does, and the project has none:

- All five prices failed the frozen exchange test (E-0185 r40).
- The exact DP on p69 reproduces H7, the plan that lost 18 pp to HX1017 (`E-0187/log.md` 04:42; `step3.md` "New fact").
- `step3.md` itself concedes that an allocation-test win in that currency is not accuracy evidence.

**Why now.** The step-3 table says Q9 is locally worse than HX on 2-bit heads (1.81x T, 2.37x S) and much better on wide heads (0.69, 0.44, 0.20, 0.12 at 3, 4, 6, 8 bits). If that is real, uniform Q9 damages the 55 % majority of heads and wins only through the wide ones. A mixed plan should then beat Q9 with no byte moved.

**The test.**

1. From the calibration replay table (r30, already computed), set each head's layout to its argmin over {HX, Q9} at its HX1017 width; add Q3 and Q5 only if byte-identical.
2. Freeze the plan, the count of heads per layout, and the predicted held-out local-error change.
3. If the held-out table predicts under about 5 % aggregate change, stop here with no GPU.
4. Otherwise run EX / HX / Q9 / MIX on the stage-1 forced panel (T40 + S15, same scorer and gain definition as `results/prereg.md`).

This needs a per-head layout mask in `hook187` and about 2–3 GPU-h (my estimate from stage 1's roughly 4.7 GPU-h for six arms). E-0187 has roughly 12 of its 34 GPU-h left by my tally of `jobs.jsonl`.

**This test also answers the gate failure causally.** The frozen reading (`step3.md`, G-V) assigns the 2-bit gap to input drift, since both own-input parities pass (R0 A1 0.002, Q9 7e-5). MIX settles it by intervention:

- **MIX beats Q9 in both strata:** the local table governs. It is the first prospective, equal-byte allocation result of the project's own, and the law work (swamping vs. PACE decay) gets a concrete target: predict each head's layout from calibration statistics. MIX joins fresh free generation as an arm.
- **MIX ≈ Q9 or worse:** 2-bit heads gain from Q9 through other heads' cleaner inputs, not locally. Local per-head tables are then unusable for any allocation, HXQ included. Cross-head propagation is modelled before more law fitting; laws187 and HXQ are dropped.

#### How the Q9 verdict changes this

- **PASS:** Q9 is the platform. Run MIX next, then GGA+PW at an exact byte match.
- **INCONCLUSIVE** (plausible: half-width about 3.2 pp at 634 pairs): read the cap / finished-wrong split. Run MIX on the forced panel anyway, as it is the candidate stronger arm. Generate more fresh Zebra (the generator is proven byte-reproducible, `E-0187/log.md` 03:35) only if the point estimate is at least 2 pp.
- **LOSS:** forced KL halved without an accuracy gain. Stop all KL-screened allocation work, MIX included. The KL-to-accuracy link becomes the subject (E-0185 r41: half the headroom is caps, half finished-wrong).

#### Against the alternatives

- **Continuing as chosen** (find the 2-bit root cause, then laws → HXQ) is blocked by its own frozen gate, and it ends in a plan priced in the p69 currency that accuracy contradicted. MIX reuses the same table and reaches a decision in one forced panel.
- **E-0188 funded sidecar** (step-2 A) is the strongest alternative. It is built, smoke-passed, and costs about 1.3 GPU-h, so launch it alongside; it does not compete for attention. I rank it second for two reasons: its donor plan DPR narrows 162 heads using p69 (the same weak currency), and its own prediction is SELECTIVE or INCONCLUSIVE (`E-0188/log.md` 05:19). The best bounded arm so far, SC8c, recovers 0.31 / 0.30 of F unfunded (04:55).
- **Outside the project:** PACE rounds once every eight generated tokens and keeps long-retention heads at 8 bits ([arXiv 2610.29545](https://arxiv.org/abs/2610.29545)). Its abstract mentions only 4- and 8-bit settings and no link between period and width. I opened only the abstract page, so "no per-head period in PACE" is unverified against the full text. A per-head layout rule driven by a width-dependent deferral penalty at 2 bits would therefore be a distinct claim, if MIX holds.

#### Progress

**Last six hours (about 10:45–16:45): none.** No run, no notebook line, no scoring.

**The window before that (03:51–06:10) executed last review's choice well:**

- **Gate failure diagnosed correctly.** r10's parity failure was a gate-design artefact; r11's tied-input rows proved it, and it showed the incumbent drifts more than Q9 under free inputs (median 0.37–0.39 vs. 0.15).
- **B1 resolved.** The combined 634-pair scorer was built and tested 37/37 (04:03).
- **Fresh stage 2 generated.** All 18 jobs landed.
- **Width × period table built.** Recorder and replay cost about 0.4 GPU-h for the replay itself (r21, r30, r31).
- **E-0188 stage 1 scored.** Write-time Ω̄-QERA matches the oracle (0.89 / 0.85 of F) but assumes a dense correction state. H2 and H3 are dead by their frozen rules, and correction along the current query is harmful.

**What last direction's test established, left open, or never tested:**

- **Established:** within-head tables are cheap, and replay arithmetic is exact on own inputs.
- **Left open:** the Q9 accuracy verdict (data complete, unscored), and the cause of the 2-bit gap.
- **Never tested:** the law comparison, the plan-level rerun, and HXQ. G-L was correctly withheld after G-V failed. The plan-level rerun (G-P) was frozen as "reported regardless of G-L" but was not run either.

**Over three days:**

- Codec and allocation both matter by tens of points: quad +11.6 MATH, Eq. 8 + quad +39.0 over GGA+PW at 7 MB (E-0173, E-0177).
- Every one of the project's own prices failed prospectively (E-0183 B2T, E-0182 plan D, E-0185 r40).
- Q9 is the only equal-byte gain of its own design, and its accuracy answer has been sitting on disk for about ten hours.

#### Root cause

This period's stall is operational, not scientific: the coordinator stopped after 05:27 while jobs were in flight, and nothing picked up the finished outputs. The idea-to-test chain worked: Q9 went from idea to gated accuracy data in under seven hours.

The standing scientific weak link is unchanged: there is no trustworthy currency between heads. That is why I recommend a test that does not need one.

#### Uncertainties

- I could not read `val187.json`, the stage-2 outputs, or the replay tables; they are on gs14 or `/data-store1`. The 2-bit reasoning rests on the 05:20 log line.
- MIX's implementation cost in `hook187` and its GPU cost are my estimates.
- I did not confirm that Q3 and Q5 are byte-identical layouts.
- The remaining E-0187 budget of about 12 GPU-h is my tally, not a ledger figure.



Sources:
- [PACE: Periodic and Channel-Aligned Encoding of Four-Bit Recurrent States (arXiv 2610.29545)](https://arxiv.org/abs/2610.29545)

## D2 (direction)
- next: Score the completed E-0187 fresh Q9 verdict immediately, then decompose local and inherited read error on the 16 recorded R0/EX/Q9 histories and test whether the resulting marginal width predictions survive an equal-byte intervention.
- why: The failed two-bit gate compares local error with total trajectory error. Establishing whether the discrepancy changes marginal bit values addresses the central gap between accurate replay predictions and poor allocations.
- evidence: E-0187/jobs.jsonl r13-r20 all required generation jobs complete by 06:07; process/check_news.txt idle since 06:10; E-0187/log.md r31 05:20 two-bit Q9/HX 1.81 vs 0.94 T and 2.37 vs 1.20 S, own-input parity A1 0.002 and 0.00007; results/bytes187.json 421/768 two-bit heads; E-0185 r40 no price passed; E-0178/report.md B2 +6.2 MATH and -61.7 Zebra.
- test: On the same 16 saved histories, separate local error, inherited error and their signed cross term. Compare predicted two-to-three-bit benefits under common inputs, own inputs and total error. Freeze two equal-byte packages ordered differently by the models and test them prospectively on unused forced histories.; cost: CPU fresh scoring, estimated 0.1-0.4 GPU-h recorded replay and 1-3 GPU-h small intervention, plus implementation time. No new full-cap generation required for the diagnostic.
- decide: If marginal choices survive, resume width-law and plan rejection tests under an explicitly new marginal gate. If the interaction reverses choices and predicts the intervention, develop a propagation-aware width cost. If both fail, move to direct reasoning-phase and answer-phase causal sensitivity. Apply the frozen Q9 accuracy verdict independently.

### D2: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Score the completed Q9 accuracy experiment immediately, then spend the next six hours establishing whether a head’s marginal value of an extra bit survives propagation through the model.** E-0187 has already collected almost everything needed for the first test.

The strongest new research opportunity is to separate two sources of read error mathematically and experimentally. One is generated locally by quantizing a recurrent state. The other arrives through inputs already changed by quantization elsewhere in the network. The current width model measures the former, while its validation target includes both.

This distinction could explain why the project repeatedly predicts local errors successfully yet chooses poor allocations. It also gives a specific, inexpensive way to decide whether the existing width-law investigation is salvageable.

#### What changed in the last six hours

There was **no recorded research progress during the six-hour review window**. The 16:45 hourly check reports all ten open investigations idle since 06:10 (`process/check_news.txt`). The last recorded experimental interpretation was around 05:27. The project state page still describes the situation before several subsequent experiments (`RESEARCH.md`).

The important developments since the previous review happened earlier this morning.

| Investigation | New evidence | Remaining question |
|---|---|---|
| E-0187, Q9 accuracy | All nine required pairs of generation jobs finished successfully by 06:07. A combined fresh-item scorer was implemented and tested. | Does Q9 improve generated accuracy? No scored verdict is visible in the reviewed records. |
| E-0187, width model | All eight recorders and both replay jobs finished. The frozen validation gate failed specifically at two bits. | Does the discrepancy affect the marginal value of width, or mainly the absolute error level? |
| E-0188, write correction | A causal correction approached the oracle in the dense-state experiment. The bounded-state pilot finished at 05:52. | Does useful correction survive its actual storage cost? No bounded-state verdict is recorded. |

Sources: `experiments/E-0187/{log.md,jobs.jsonl}`, r13–r31; `experiments/E-0188/{log.md,jobs.jsonl}`, r5–r13.

The immediate speed problem is therefore the delay between completed experiments and decisions. The GPU work required for the next important decision has largely been paid for.

#### What the previous direction established

#### Q9 is ready for an accuracy verdict

The previous review’s combined-scorer issue was resolved. `E-0187/code/score187fresh.py` checks the exact 88 fresh MATH and 546 fresh Zebra pairs, including item identities, arm membership and labels. Its synthetic tests passed 37/37 (`results/test_score187fresh.log`, 04:03).

The initial kernel parity failure was investigated appropriately. In r11, independent forward passes drifted even for incumbent HX, whereas matched-input one-step replay passed for both arms. The gate was amended before accuracy output, with the change documented in `results/prereg_s2.md`, Addendum C. Both arms allocated 6,997,760 bytes of state and queue tensors per row, with Q9's separate four-byte phase counter disclosed.

The generation records show successful completion of `s2_00`, `s2_01` and `s2f_00` through `s2f_06` for both arms. The final Q9 job finished at 06:07:31 (`E-0187/jobs.jsonl`). Successful exits establish readiness to score, subject to the scorer’s completeness checks. They establish no accuracy result.

Run the frozen scorer first. Report the pooled interval, both task intervals, cap and finished-wrong decomposition, and measured throughput. The primary pool is 86% Zebra. Even a passing pooled result leaves MATH comparatively uncertain.

A Q9 win would establish a promising codec improvement at the incumbent widths. The user's G-80 width-cost objective would remain open.

#### The width replay produced a more informative failure than expected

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

#### The missing mechanism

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

#### Cheapest decisive test

#### 1. Recover the existing evidence first

Use the 16 validation histories carrying R0, EX and Q9 recordings, including 10 T and 6 S histories. Their identities are already fixed in `E-0187/results/rec_manifest.json` and `results/replay_val.txt`.

On these same histories, compute the decomposition above for HX and Q9 at incumbent widths. Report per-width and per-depth contributions, including the signed cross term, separately for all writes and writes after the first 16. Reproduce both the local and engine ratios on the identical subset before attributing the discrepancy.

The necessary Q9 inputs, boundary states and EX inputs were deliberately recorded for parity. No new generation is needed. The current replay reports aggregate squared errors and will need a small extension to retain the component sums.

#### 2. Test the marginal width response

For the same recorded inputs, replay each head at two and three bits under both layouts. Compare these three estimates of the two-to-three-bit benefit:

1. The existing common-R0 local model.
2. Local error on each arm's own trajectory.
3. Own-trajectory error including the inherited component and its cross term against the EX reference.

Freeze the comparison before looking at its result. Measure how often the methods disagree on profitable byte-balanced exchanges and how much predicted improvement is lost by using the simpler estimate. Use paired history resampling and report T and S separately.

The decomposition's first purpose is diagnostic. EX-dependent quantities should become an oracle for evaluating a causal approximation, never an unacknowledged serving requirement.

#### 3. Make one prospective intervention

Fixed-input replay alone cannot establish what happens when an allocation changes upstream computation. If the estimates disagree materially, choose two equal-byte packages that the local and interaction-aware models rank in opposite orders. Keep their codec, total bytes and width histogram matched. Select packages using calibration data alone, with no hand-selected layer ranges.

Run those alternatives and the incumbent on a small unused forced-history panel. Measure downstream read error and the existing forced-window diagnostic, with the predicted ordering committed beforehand. Include a case where early layers donate bits, since the earlier experiments established that donor choice matters.

This is the decisive comparison. A model that can explain the old failure but cannot predict a new intervention has not supplied an allocation principle.

**Estimated cost:** CPU scoring immediately, roughly 0.1–0.4 GPU-hours for the additional recorded replay before implementation overhead, then approximately 1–3 GPU-hours for a small forced intervention. The replay estimate is based on r21's measured 13 seconds per full history and r30–r31's actual completion times. The intervention cost is a planning estimate and should be checked with a small batch.

#### Decisions

- **If marginal width choices survive the discrepancy**, retain the local model for allocation under a newly specified marginal validation test. Preserve the original failed absolute-error gate in the record. Resume the frozen width-law comparison and the independent E-0185 plan rejection test.
- **If inherited error or the cross term reverses profitable exchanges and the intervention confirms it**, develop a propagation-aware width cost. Estimate which local read perturbations create downstream damage using calibration trajectories, with a simple local-only rival and a held-out intervention test.
- **If neither model predicts the intervention**, retire this read-error family as a sufficient allocation objective. Move to direct causal measurements of answer-phase and reasoning-phase sensitivity, using the existing format-rescue evidence.

Independently, a Q9 accuracy loss should retire fixed-width Q9 under the frozen rule. The same marginal investigation remains valuable on HX. An inconclusive Q9 verdict warrants no superiority claim.

#### Why this direction matters now

The preceding three days reveal a consistent pattern.

**December 19–20.** The project explored plan selectors, residual carry, new width prices and rounding. The strongest published comparison established that a good allocator using GGA's existing Eq. 8 could produce substantial gains. At 7 MB it beat native GGA+PW by 22.7 MATH points, rising to 39.0 with quad (`E-0177/report.md`, 12-20 17:12). That established the value of the allocation problem while leaving the original cost-model contribution unresolved.

The first strong warning about the research method came from E-0178. B1 predicted held-out replay exchanges with 95.3% agreement, slightly below a flat mean at 95.6%. B2 subsequently gained 6.2 MATH points on 730 confirmation items and lost 61.7 Zebra points on 546 items. Among its 593 finished-wrong Zebra outputs, 435 omitted the required solution object (`E-0178/report.md`, 20:3x and 21:27).

**December 21.** The task-specific failure reproduced in E-0183. E-0184 then showed that stopping quantization at the first answer token restored formatting on the selected failure set by 72.9 points. Repairing the starved layers recovered 67.7 points (`E-0184/results.jsonl`, 12:32). This supplies a concrete causal mechanism for one failure of allocation.

The same investigation found that funding a useful upgrade from different donors changed its effect substantially. Yet every tested price failed E-0185's frozen plan-level rejection test under the assumed exponential width law, including the future-read oracle and Fisher-weighted variant (`E-0185/log.md`, r40, 22:11).

**December 21–22.** E-0185 produced a valuable mechanistic result. Removing a small future-read component recovered most forced-window damage, and the result survived matched-energy controls and cross-scoring on unseen reads (r46 and r54). E-0187 translated that insight into a practical experiment. Q9 lowered forced KL from 0.0213 to 0.0089 in T and from 0.0189 to 0.0100 in S, while funding a separate buffer by reducing widths failed (`E-0187/log.md`, r9, 02:43).

Now r31 shows exactly where the local measurement diverges from the deployed system.

The weak link across these investigations is **the transition from a local mechanism to a prediction about an allocation intervention**. There has been considerable idea generation and increasingly good experimental engineering. Most successes have been judged within the same quantity that generated the idea. The adverse evidence arrives later, after optimizing a full plan or generating thousands of tokens.

This also affects the current proposed allocation competition. The exact optimizer on p69 reproduces the previously inferior H7 allocation to within three heads. H7 lost approximately 18 accuracy points to HX1017 (`E-0187/step3.md:95–97`). Held-out regret priced in that same currency is useful for comparing width-response approximations, but it cannot settle whether the currency itself is suitable.

#### Comparison with the alternatives

| Direction | Credible benefit in six hours | Main limitation |
|---|---|---|
| Continue directly toward HXQ | Several competing laws and an exact optimizer are already implemented. | The two-bit gate failed, and the common layer valuation already prefers an inferior plan. |
| **Measure marginal width effects and propagation** | Explains the new failure using existing records and tests a genuinely different allocation prediction. | A full intervention is needed to establish transfer beyond fixed-input replay. |
| Expand E-0188 bounded correction | Could produce another hardware-friendly codec improvement if a small sidecar survives funding. | The strongest result relied on dense accumulated correction, and the bounded result remains unscored. |

E-0188 deserves a prompt reading of its completed pilot. Its rank-eight write-time QERA result recovered 0.886 and 0.847 of full correction in T and S. The 04:55 review correctly identified the dense accumulated state behind that result. The more deployment-relevant 520-byte-per-head sidecar recovered about 0.31 and 0.30 before funding (`E-0188/log.md`, 04:54–04:55; `RESEARCH.md`). The r13 bounded pilot provides an inexpensive decision on whether that branch merits expansion. I would keep it secondary until the funded comparison gives a reason to change priorities.

For the immediate research question, the existing experimental records provide a stronger discriminating test than another external method search. The project already possesses the matched trajectories needed to investigate its central unresolved assumption.

#### How to make progress faster

Make every completed calibration experiment produce a decision as soon as its final required output is available. The current delay since 06:10 is longer than the entire proposed diagnostic.

For subsequent ideas, require one predicted disagreement with a strong rival on a feasible intervention before allocating a large generation run. Preserve the 16,384-token cap for actual accuracy verdicts, as the user's earlier cap-cut experiment showed substantial ranking and accuracy distortion (`process/goal_sources.md`, G-110). Save time by reducing arms and histories in the first test.

The most valuable result of the next six hours would be a demonstrated answer to whether a locally measured extra bit retains its value after the network responds. Even a negative answer would remove a major source of repeated experimentation.


## The researcher's choice
{"review": "process/review/1222-1645", "time": "2026-12-22 16:56", "chosen": "own: Q9 verdict landed INCONCLUSIVE (-1.7 [-4.1,+0.6]) and every Q9 loss is a Q9 cap hit (Q9-only vs HX-only caps 37 vs 16, p~0.005; when both close Q9 is as accurate or better). So forced-window KL halved while the failure-to-close hazard rose: D1's MIX (screened by the same local KL table) is premature; D1's LOSS branch (KL-to-accuracy link) and D2's propagation diagnostic both apply. Primary: the closing mechanism of Q9 on the 37 Q9-only-cap pairs (teacher-force the HX trajectory that closed through HX and Q9 states; per-step KL and log p of the closing tokens near the HX close point, by layer/width/commit phase). Secondary on CPU: D2's local/inherited/cross decomposition on the 16 recorded histories. E-0188 A main launched (r14).", "why": "Accuracy verdict shows the loss is entirely termination; any KL-screened allocation (MIX, HXQ, laws) cannot be trusted until forced KL is shown to see the closing decision", "test": "On the 37 Q9-only-cap pairs, is Q9's log p(closing tokens) at the HX close point lower than HX's (paired, CI excludes 0) while its mean forced KL is lower, and does restoring exact state only at commit-phase boundaries (or only on 2-bit heads) close the gap?"}
