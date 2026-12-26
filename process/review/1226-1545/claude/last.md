# Research review 1226-0945 (2 of 2 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-26 09:00.
Reviewers: codex, claude (Gemini is off in kit.json: Gemini sits out).
Track kv is worked on by a session of its own beside the lead's: KV cache precision under fixed memory as the output grows; E-0572 / E-0573 of qtopics continue here (E-0195)

Choose on the wake that shows it: `python3 scripts/lab.py choose 1226-0945 <D1 | D2 | both | "own: ..."> --why "..." --test "<the next decisive test>"` (one answer per review, the root decisions.jsonl). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## D1 (direction)
- next: Finish step 112 and add I7-early on the 198 long-prompt puzzles, using I7 state with K8's exact KV narrowing schedule. Measure the state benefit and KV opportunity cost separately before designing another joint score.
- why: The existing joint schedules show no aggregate gain, but their net results cannot distinguish two valuable effects cancelling from an exchange with no value. The new G8 plan is much quieter than the wider state already tested. The stronger static KV result also makes the baseline urgent.
- evidence: E-0194 log.md r1175, r1192, r1195, r1218, r1221 and 09:08, 09:31-09:42; plan.md steps 109 and 112. KB 92.0 enforced, JB 91.6, KU 91.3; exact reference about +7 points on 198 puzzles; I7/G8 KL x1000 10.2/3.8. E-0195 r14 PM-KVQ 53.9 vs stronger static KF 55.5 at 159 MB.
- test: Paired K8 minus I7-early measures wider-state benefit, KI minus I7-early measures delayed-KV benefit, and K8 minus KI measures their net exchange. Report natural and enforced correctness, confirm promising effects on a second seed, and check the stronger static versus progressive KV code with state fixed.; cost: One additional 198-item arm, estimated 0.8-1.5 GPU-hours from steps 109 and 112, plus about 2-4 GPU-hours for paired second-seed confirmation if warranted. Stronger-code port and measured packed peak are separate costs.
- decide: If both components are appreciable, prospectively test G8 to I7 at the first extra KV release and derive a crossover score. If one dominates, adopt the simpler winning allocation. If both are small with adequate precision, move to a longer regime with demonstrated loss under strong KV storage. Treat wide intervals as unresolved.

### D1: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Finish step 112, then measure the price of the extra state memory separately from its benefit.** One additional generation arm on the 198 long-prompt puzzles can do this. It is the cheapest way to find out whether there is a useful joint allocation decision at the current budget.

Run the 7 MB I7 state with exactly the KV narrowing schedule of the 8.54 MB G8 state. Leave the saved 1.54 MB unused in this diagnostic arm. Call it `I7-early`.

| Comparison | What it measures |
|---|---|
| K8 − I7-early | Benefit of the wider state at identical KV precision |
| KI − I7-early | Benefit of keeping KV wider for longer at identical state precision |
| K8 − KI | Net return from exchanging KV memory for state memory |

All three fit the existing cap wherever K8 fits. The first two differences sum with opposite signs to the third, so the experiment distinguishes a worthless exchange from two valuable effects cancelling each other. Use identical items and seeds, paired uncertainty, natural delivery and enforced correctness. Retain the full 634-item reading of step 112.

This distinction determines whether to pursue a new score. If both effects are substantial, the project has finally located a consequential decision for its joint model to predict. If neither matters, the best next move is to change the operating regime. If only one matters, use that simple allocation as the new baseline.

The user's goal remains a novel, theory-grounded dynamic allocator that beats both the strongest static allocation and progressive KV alone at equal measured peak memory. The user also asked this morning for the project's own score and search alongside the benchmark. This experiment serves both requests (`CHARTER.md` §1.1, E-0194 `plan.md` steps 106 and 110).

#### What changed in six hours

The last review's chosen direction produced the most useful result of these three days. The project made the transition from explaining state compression to testing actual dynamic allocation.

**The order question is largely settled for the schedules tested.** Early state precision had a surprisingly persistent benefit in isolation. After narrowing, damage was still only 67% of the always-narrow state's damage 1,024–2,048 tokens later (E-0194 r1159, 04:08). Nevertheless, in the matched-final-width replay, KV first beat state first, .0277 versus .0348 KL. Once the widths met, the difference disappeared. Choosing the order separately for each text offered no demonstrated advantage (r1175, 05:46).

The benchmark then overturned the optimistic interpretation of that replay.

| E-0194, 634 development items, one seed | Natural correct by 8,192 | Enforced correct |
|---|---:|---:|
| Static SP | 74.9 | 90.1 |
| Progressive KV KO | 81.4 | 91.8 |
| State first JS | 80.3 | 91.5 |
| Blockwise progressive KV KB | 80.1 | 92.0 |
| KV first, state later JB | 78.2 | 91.6 |
| Wider state throughout KU | 77.4 | 91.3 |

Sources are r1192 at 07:58, r1195 at 08:15 and r1218 at 08:54. At the common **60.2 MB computed cap**, the two joint schedules each lost about 0.3 points against their respective KV-only controls under enforcement. Their upper confidence limits were +1.1 and +1.4. The large early FP16 stage has earned retirement here.

There are two important qualifications.

- Step 107 corrected the premature KV switches of step 106. The two benchmark orders therefore have different KV controls. Their findings support dropping both tested schedules. They do not establish a general accuracy ranking between orders.
- The comparison is still by ledger. The driver stores two-bit blocks in a three-bit layout and excludes simultaneous conversion copies (`experiments/E-0194/code/joint112c.py:6`). Measured peak remains outstanding. The current accuracy experiments explicitly acknowledge this limitation.

**The opportunity is concentrated.** All 13 net additional correct answers of the exact-state, three-bit-KV reference over KO occurred in the 198 longer-prompt puzzles. The exact reference was about seven points ahead of KB there. The other 429 items that could accommodate the 11.45 MB state showed no corresponding net advantage (E-0194 `plan.md` step 109 amendment, 08:07; `log.md` 08:54).

This is a good reason to use the 198 for diagnosis. It is inadequate evidence that seven points are recoverable by improving state alone. The exact reference also retains three-bit KV throughout. Moreover, X6's exploratory +3.5 points over KU on these puzzles came with extra KV capacity during thinking on 150 of 198 items. The researcher correctly withdrew its interpretation as a clean upper bound at 09:08.

**The search work produced a useful negative result.** On the broad joint panel, the published gradient cost G ordered 72% of exchanges correctly, I 77%, and S 92% after the second label draw (r1187, 08:03). The panel did not contain the close comparisons that determine the actual allocation. The new signed-over-time score H then made plans with 2.89 and 2.58 times the damage of G at the two budgets, losing on every fresh text (r1221, 09:31). Dropping H was justified.

The useful discovery is that the existing per-write costs already make much quieter states. At 7 MB, I7 has 10.2 versus HX1017's 25.5 in KL × 1,000. At 8.54 MB, G8 has 3.8, comparable to the 11.45 MB uniform six-bit state. This reopens the wider-state question after KU's failure. Step 112 is the right experiment to run now (r1230–r1233, restarted 09:32).

#### Why the project has been slow

The limiting factor has been **choosing what to predict before establishing which decision can change benchmark accuracy**. There is substantial experimental throughput and a healthy supply of mechanistic ideas. The delay comes from repeatedly learning that a well-explained quantity is insufficient for the next decision.

The three-day record makes this unusually clear.

- **December 23.** Correcting a weak recurrent write recovered 8.4 accuracy points for W5S on math. The targeted intervention recovered 2.36 nats of the forced closing deficit (E-0191 r153, r159). This was a productive causal result.
- **December 24.** Correcting the gain introduced by repeated KV rounding recovered 11.6 of 14.9 lost points on forked texts (E-0193 r13, r22, r27). On math, a common deadline reduced the three-bit versus two-bit KV gap from 18.9 to 4.2 points and the state gap from 13.6 to zero (r24). These findings already suggested that improving an encoding and improving delivery could account for much of an apparent allocation advantage.
- **December 25.** The 746-item comparison reduced HX1017's advantage over DB7 from 22.1 to 5.9 points under a common deadline (E-0194 r1062). The systematic rounding law reproduced most of the natural gap, and exchanging old-content retention reproduced the advantage (r1079, r1105, r1095). This supplied a plausible mechanism and a genuinely promising score.
- **December 26.** The retention score won by 5.5 enforced points at 7 MB on the fresh comparison (step 99, r1149), then lost by 14.5 at 6 MB (r1165). At that budget both plans collapsed. The hard-math law experiment still supports retention as a cause, while leaving which heads to protect unresolved (r1157). The new gradient work has now encountered the same distinction between explaining a panel and choosing a winning plan.

The right lesson is to retain the causal work and demand a prospective decision from it earlier. A score should first predict which of two feasible exchanges improves delivered answers, with the forecast frozen before the benchmark. A convincing theory of why H fails would be useful, so finish the inexpensive step 111. I would defer expanding that investigation until the exchange above shows that another score could improve the decision.

#### The strongest alternative

**The strongest alternative is that better low-bit KV storage removes enough of the apparent dynamic advantage to change the problem again.** This possibility became materially stronger in the final minutes of this review.

At 09:41, E-0195 r14 reported that PM-KVQ's 53.9% at 159 MB beat ordinary static KVarN by 8.2 points but trailed static sign-pattern KVarN's 55.5 by 1.6 points, with interval [−5.9, 2.7]. The nominally unrestricted four-bit arm reached 60.5. The KV researcher appropriately withdrew the earlier general claim of a dynamic advantage.

These are 32K math results with FP16 state and different memory accounting. They cannot settle the 8K hybrid benchmark. They are sufficiently consequential to make a stronger-code comparison mandatory before investing heavily in a joint method. The KV track already has the right next controls in progress, especially A17F and SF (E-0195 r59–r70). Its uninterrupted controls are also important given the earlier restart advantage (`experiments/E-0195/plan.md` steps 1–3c).

The cheapest observation that could change my recommendation is the stronger static code against progressive narrowing with the same code on the 198 puzzles, holding the state fixed. Recompute both schedules from the new codec's bytes. If the static code closes the gap and the proposed exchange also shows little room, move the main study to a longer-output regime with demonstrated residual loss under that code.

There is a second inexpensive capacity check worth doing before building a conversion between two compressed states. The current driver reserves 8,388,608 bytes for the exact KV window (`joint107.py:20,112,178`). One 128-token half of that window represents about 4.19 MB gross, substantially more than the 1.54 MB state exchange. Determine whether one block can be encoded earlier with the existing grouping and bounded workspace, then test the resulting accuracy cost. The original [KIVI residual-length ablation](https://arxiv.org/html/2402.02750v1) found comparable results at residual lengths 32 and 128 in its setting. Its group size and models differ, so the observation motivates a test only. A cheap window reduction could make a wider fixed state feasible and eliminate the need for an elaborate joint switch.

The intellectual contribution remains open. [PM-KVQ already derives progressive narrowing from a final-width memory budget](https://arxiv.org/html/2505.18610v1). The project's strongest opportunity is to establish when the future value of preserving recurrent state exceeds the future value of preserving old KV, and to predict that crossover. The current joint derivation already recognizes that the two error histories differ and that state widths need not decrease monotonically (`process/derivations/joint1/draft1.md`, review 1 and D1–D6). It now needs measured, separate returns on the actual exchange.

#### Decision for the next six hours

Read step 112 first. Add the single matched-schedule arm immediately, while the KV track finishes its stronger-code controls. Use an independent second seed on the 198 before treating a promising decomposition as established. These puzzles were selected after observing the reference gap, so reserve fresh items for confirmation.

For speed, freeze a practical threshold before looking at the new arm. I suggest three points on the selected puzzles for deciding whether either component merits further investigation, with paired intervals reported. This is a proposed development threshold, not a charter acceptance criterion. If the intervals remain wide, the result is unresolved.

If the state gain and KV cost are both appreciable, the next original hypothesis is that their relative importance changes across the generation. Test that by comparing an early wider state followed by a conversion to I7 **at the first moment the wider state would otherwise force extra KV narrowing**, against KI and K8. This gives the same KV schedule as KI while preserving the wider early state. It differs from the discarded FP16 schedules in both its cost and its timing. Build it only after the decomposition earns the conversion work.

## D2 (direction)
- next: Move the joint benchmark to the items where memory decides the answer: a hard panel (5-6-house and long-prompt puzzles plus hard maths from the 634 development and 746 never-used items, 2-3 seeds, at least 500 item-seeds). Freeze room = EE - KB there, then run K8 and KI against KB under the enforced end. Read step 112 on its 198-item line first; park step 111. Beside it, apply the enforced-end reader to track kv's recorded 32K texts (4 bit, KF, PM-KVQ at 159 MB).
- why: On the pooled 634 items the whole room over KV-only narrowing is 1.8 points with a 1.6-point half-width, 463 items are at 99.6 % in both arms, and five state arms returned no gain; a sixth and seventh are running on the same scale. The room on file is in the hard stratum (7-8 points), where the only state arm that moved was read. KL panels separate plans but have failed to predict answers four times.
- evidence: E-0194 step107.txt lines 1-5, 19, 63 (EE 93.8, KB 92.0, JB - KB -0.3 [-2.1, 1.4]; maths natural -17.0, enforced 0.0); step109.txt (5-6 houses EE 75.0 / KB 67.4 / SP 60.6; 198 long-prompt EE - KU +7.6 [3.5, 12.1], X6 - KU +3.5 [0.0, 7.1]; KU - KB -0.6 [-2.2, 0.9]); step110.txt (G7 11.1, I7 10.2, HX1017 25.5, G8 3.8, U4S 12.0, H7 / G7 2.89); log r1159, r1175, r1192, r1195, r1218, r1221; E-0195 log r8, r14 and read_static.txt (PM-KVQ - KF -1.6 [-5.9, 2.7], room about 5 [0, 10] all in ending); joint1/draft1.md D5 (state can free 18.2 MB).
- test: On the hard panel, enforced end, paired: EE, KB, K8 (G8 8.54 MB, KV pays), KI (I7 7 MB); room re-measured on the never-used part before any method arm is read. Separately: enforced end on track kv's recorded 32K texts for 4 bit, KF, PM-KVQ.; cost: 6-10 GPU-h for four arms on about 500 hard item-seeds (1.5 GPU-h per arm per 634 items on record); 2-3 GPU-h for the three 32K enforced-end reads; no new code beyond the item list.
- decide: if K8 (or KI) recovers 3 points or more of the room with the interval off 0 then build the true dynamic arm J6 at 54.7-57.6 MB and run the owed rivals at equal bytes (GGA+PW + PM-KVQ schedule, strong 2-bit code); otherwise, if EE keeps its room and both are flat, stop choosing plans by any KL price and ask what the exact state holds on long puzzles; if the room itself shrinks on fresh items, report that a fixed compensated 7 MB state plus lazy KV suffices at 8K and move the lead's state arms to the 32K point. If the 32K KV loss vanishes under the enforced end, the common currency is the signed effect on closing and the user must choose the endpoint.

### D2: the reviewer's whole analysis (read it all before choosing)

#### Research review 1226-0945

#### Recommendation

**Stop testing methods on the pooled 634-item benchmark at 60 MB / 8,192 tokens. Move the joint question to the items where memory actually decides the answer, and read step 112 there first.**

Six hours of well-run tests show that the pooled benchmark cannot separate any state idea from KV-only narrowing:

- **The whole room is 1.8 points.** Exact state 93.8 against KV-only block-wise narrowing (KB) 92.0, one seed, about 11 items (`step107.txt` line 3).
- **The interval is as wide as the room.** Paired comparisons have a half-width of about 1.6 points.
- **Most items are saturated.** 463 of 634 items are right 99.6 % of the time in both arms, and only 181 texts ever lower KV at all (`step107.txt` lines 1 and 5).

Five arms have now returned "no gain" or "open" at this point: JS, JB, KU, SU and X6. Step 112 (KI and K8, r1230 to r1233) is a sixth and seventh on the same scale. Its own forecast is +1.0 to +1.5 against a win threshold that needs nearly the whole room.

The room is on file, in one stratum, under the enforced end (`step109.txt`):

| Stratum | n | Exact state (EE) | KV-only (KB) | Best static (SP) | Exact minus 8.5 MB state (KU) |
|---|---|---|---|---|---|
| All items | 634 | 93.8 | 92.0 | 90.1 | +2.5 [1.1, 4.1] |
| 5 to 6 houses | 132 | 75.0 | 67.4 | 60.6 | +8.3 [3.0, 14.4] |
| 198 long-prompt puzzles | 198 | 86.4 | 79.3 | 74.7 | +7.6 [3.5, 12.1] |
| 2 to 4 houses | 414 | 99.5 | 98.8 | 98.1 | not reported |
| Maths | 88 | 95.5 | 96.6 | 96.6 | +1.1 [-3.4, 5.7] |

On the hard stratum the state effect is 7 to 8 points, and dynamic against static is 5 to 7. The 198 long-prompt set is also the only place a state arm has moved: X6 (11.45 MB, over the cap) was +3.5 [0.0, 7.1] over KU.

#### The test

1. **Build a hard panel.** Take every 5-to-6-house and long-prompt puzzle from the 634 development items and the 746 never-used items, add hard maths, and run 2 to 3 seeds. Aim for at least 500 item-seeds; I did not count how many the never-used pool holds.
2. **Freeze the room before any method arm.** Room = EE minus KB on that panel. The 132- and 198-item sets were picked after reading step 109, so re-measure the room on the never-used part.
3. **Run four arms under the enforced end:** EE, KB, K8 (the 8.54 MB plan G8 from the published cost and integer program, paid for by KV) and KI (the 7 MB plan I7).
4. **Read step 112's pooled result as secondary.** Its 198-item line is the one that matters, at about ±4.5.

K8 is the arm with a real argument behind it. G8 is as quiet at 8.54 MB (KL 3.8) as all heads at 6 bit at 11.45 MB (3.7), and that 6-bit state is what recovered half the gap in X6 (`step110.txt`; log 09:31). KU's "no gain" tested the poor 8.54 MB state U4S (KL 12.0), not the budget.

#### What each outcome changes

- **K8 recovers 3 points or more of the room, interval off 0.** This is the first in-cap joint gain: KV narrowing pays for a better state on long hard problems. Next come the true dynamic arm (J6 at a cap of 54.7 to 57.6 MB, log 08:04) and the owed rivals at equal bytes (GGA+PW state with the PM-KVQ schedule, the strong 2-bit code).
- **KI and K8 are both flat while EE keeps its 7 points.** Then KL on fixed text does not buy answers even where the room is. This would be the fourth such failure after 12-22, step 96 and step 110, and the project should stop choosing plans by any KL price. The question becomes what the exact state holds on long puzzles that a 0.43x-KL plan still loses; step 29 says it is the model's own earlier work.
- **The room itself shrinks on fresh items and seeds.** Then the joint problem on this model at 8K is too small. The honest result is "a fixed compensated 7 MB state plus lazy KV suffices", and the effort should go to long outputs with the KV track.

Cost: about 1.5 GPU-h per arm per 634 items on record, so 4 arms on about 500 hard item-seeds is 6 to 10 GPU-h. No new code is needed beyond the item list.

#### Against continuing unchanged

Step 112 is valid and cheap, so let it finish. But steps 108, 110 and 111 show the pattern the last review named. Step 110 was a clean, fast kill of the researcher's own score H (2.89 times the published cost's damage, worse in 32 of 32 texts). Step 111 now asks why H failed. That is mechanism work on a dropped score, and it buys nothing toward the goal unless a KL-chosen plan first wins answers. I would park step 111 until the hard panel is read.

#### The strongest alternative nobody has measured

**Both memories may lose answers the same way: by not stopping.** If so, the two tracks are measuring one thing with two endpoints.

- The KV track's 32K result at 159 MB is "about 5 points [0, 10], all in ending", with no difference among pairs where both ended (E-0195 log 09:41).
- The lead's maths differences also vanish under the enforced end: JB minus KB is -17.0 natural and 0.0 enforced (`step107.txt` line 19).
- The KV track reads natural endings at 32K; the lead reads an enforced end at 7,392. Their verdicts cannot be combined as they stand.

The cheapest observation is to apply the lead's enforced-end reader to the KV track's recorded 32K texts for three arms: 4 bit, static KF and PM-KVQ at 159 MB. That is roughly 0.5 to 1 GPU-h per arm.

- If the 5-to-7-point KV loss vanishes, KV precision at 32K is a stopping problem. The common currency for a joint score is then the signed effect on closing, not squared distortion, and the user's 01:41 instruction (do not centre on length) needs a decision on which endpoint defines the goal.
- If the loss stays, 32K maths is a second operating point with real room, and the lead's state arms should be run there.

I would buy this now. It is cheaper than any arm running and it sets the endpoint for both tracks.

One byte fact limits the joint lever at long outputs. FP16 state is 25.2 MB and the best plan 7.0 MB, so the state can free at most 18.2 MB (`joint1/draft1.md` D5). That is about 10 % of the KV track's 159 to 185 MB. At 32K the joint decision is mostly "which fixed state"; the exchange only matters between about 8K and 16K.

#### Progress

#### Six hours (03:45 to 09:45)

About 75 runs across steps 103 to 112, plus the KV track's first 70. The last review's two directions were both taken and both answered.

| Step | Finding | Run |
|---|---|---|
| 104 | Early state precision lasts: KL share .17 just after narrowing, .67 [.62, .73] at 1,024 to 2,048 tokens later. The switch itself costs nothing. | r1159 |
| 105 | KV first beats state first by 1.26 [1.21, 1.31] in KL. No history after the two orders meet. The same order wins in every text, so this choice needs no score. | r1175 |
| 106 | Dynamic beats static: KO minus SP +6.5 [3.9, 9.0] natural, +1.7 [0.0, 3.5] enforced. No gain from the state stage: JS minus KO -0.3 [-1.7, 1.1]. | r1192 |
| 107 | Same with the better order: JB minus KB -0.3 [-2.1, 1.4]. The stage "FP16 early, 7 MB late" is dropped. | r1195 |
| 109 | KV paying for an 8.5 MB state: -0.6 [-2.2, 0.9]. No gain. | r1218 |
| 103 | With two label draws, G, I and S all pass; the default is the published cost G. The earlier "G fails" was noise in the draw and was withdrawn. | r1174, r1187 |
| 103c | 58 heads carry 86 % of the damage of an all-4-bit state. | r1188 |
| 100 | At 6.0 MB the project's own "loss of old content" score loses by 14.5 [10.6, 18.5]. Step 99's win holds at 7 MB only. | r1165 |
| 110 | Own score H dropped. Plans from the published kind of cost are 0.43 times HX1017's KL at the same bytes. | r1221 |

The KV track (E-0195) found that PM-KVQ as published loses 7.4 [3.1, 12.1] to 4 bit at 185 MB (r8). It then withdrew its own "dynamic beats static by 8.2" within five minutes: against a stronger static 2-bit code the gap is -1.6 [-5.9, 2.7] (r14, `read_static.txt`). That limit now applies to the lead's "dynamic beats static" too, since every lead arm uses KIVI at 2 bit (log 09:42).

#### Three days

- 12-23 to 12-24: why HX1017 is best (forgetting, stopping).
- 12-25: the mean law and retention.
- 12-26 early: the 7 MB head line ends with about 2 points of room.
- 12-26 morning: the first real dynamic benchmark. The dynamic and joint goal has its first measured facts: lazy KV narrowing is worth 5 to 7 points over static (KIVI code only), and no state schedule adds to it.

#### What the last direction's test established

- **Established:** the room over lazy narrowing at this cap is 1.8 points; order of release is a constant (KV first); no score is needed for it.
- **Left open:** whether a better state at the same or slightly more bytes wins where the room is (K8, KI); the strong 2-bit code on both sides; measured peak memory instead of the ledger.
- **Not acted on:** the last review's rule was "if the room is about 2 points, lower the budget or lengthen outputs before more score work". The room came in at 1.8. The work went on to steps 108, 110 and 111 at the same point. The user's 08:4x order to look for an own score explains part of this.

#### Root cause

The work is not slow and not short of ideas; seven arms and a score were built and killed in six hours. **The tests are uninformative because the endpoint is saturated.** Two thirds of the items are at ceiling, the pooled room equals the confidence interval, and the same pattern now repeats at a third operating point: 7 MB static (about 2 points), 99 MB on 12-24 (0.8 points), 60 MB today (1.8 points). KL panels then fill the gap because they do separate plans, and they have failed to predict answers each time they were checked. The fix is the evaluation set, not another score.

#### Uncertainties

- The hard strata were chosen after seeing step 109; their 7-to-8-point room may shrink on fresh items.
- Every accuracy number here is one seed, bytes are from the ledger, and the 2-bit KV code is the weak one.
- I7 and G8 use the uniform maps' compensation constants; KB's HX1017 uses its own. A flat KI minus KB cannot be pinned on the plan alone. I did not confirm which constants KB carries beyond `plan.md` step 112.
- Step 112 had no output when I read (log ends 09:42).
- I read E-0194 `log.md` from 03:40, `plan.md` steps 106 to 112, `step107.txt`, `step109.txt`, `step110.txt`, all of E-0195's log and plan, the charter goal and `gap.md`. I opened no raw generation files and ran nothing.

Source: [PM-KVQ, arXiv 2505.18610](https://arxiv.org/abs/2505.18610) (abstract opened: KV cache only, no recurrent state; "up to 8 %" at equal memory on 7B to 70B long-CoT models).


## The researcher's choice
{"review": "process/review/1226-0945", "time": "2026-12-26 09:49", "chosen": "both", "why": "D1: the one cheap arm that splits the exchange (I7 state on K8's KV schedule, 198 long-prompt puzzles): K8 - KI = state benefit - KV cost, and a joint score is only worth having if both parts are real; started now, before K8 / KI are read. D2: the pooled room (1.8) is as wide as its interval, so K8 and KI are judged where memory decides the answer: long-prompt and 5-to-6-house puzzles, development plus the 746 second-pool items; the pooled reading of step 112 stays as frozen beside it. Step 111 is finished only because its driver is nearly built (1 GPU-h), after these arms. D2's enforced end on the 32K texts goes to track kv.", "test": "198 puzzles, enforced end, paired: K8 - I7-early (state benefit), KI - I7-early (KV cost); a part counts at 3 points or more with its interval off 0. Hard panel: EE - KB re-measured on the second pool first, then K8 and KI against KB"}
