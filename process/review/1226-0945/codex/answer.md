## Recommendation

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

## What changed in six hours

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

## Why the project has been slow

The limiting factor has been **choosing what to predict before establishing which decision can change benchmark accuracy**. There is substantial experimental throughput and a healthy supply of mechanistic ideas. The delay comes from repeatedly learning that a well-explained quantity is insufficient for the next decision.

The three-day record makes this unusually clear.

- **December 23.** Correcting a weak recurrent write recovered 8.4 accuracy points for W5S on math. The targeted intervention recovered 2.36 nats of the forced closing deficit (E-0191 r153, r159). This was a productive causal result.
- **December 24.** Correcting the gain introduced by repeated KV rounding recovered 11.6 of 14.9 lost points on forked texts (E-0193 r13, r22, r27). On math, a common deadline reduced the three-bit versus two-bit KV gap from 18.9 to 4.2 points and the state gap from 13.6 to zero (r24). These findings already suggested that improving an encoding and improving delivery could account for much of an apparent allocation advantage.
- **December 25.** The 746-item comparison reduced HX1017's advantage over DB7 from 22.1 to 5.9 points under a common deadline (E-0194 r1062). The systematic rounding law reproduced most of the natural gap, and exchanging old-content retention reproduced the advantage (r1079, r1105, r1095). This supplied a plausible mechanism and a genuinely promising score.
- **December 26.** The retention score won by 5.5 enforced points at 7 MB on the fresh comparison (step 99, r1149), then lost by 14.5 at 6 MB (r1165). At that budget both plans collapsed. The hard-math law experiment still supports retention as a cause, while leaving which heads to protect unresolved (r1157). The new gradient work has now encountered the same distinction between explaining a panel and choosing a winning plan.

The right lesson is to retain the causal work and demand a prospective decision from it earlier. A score should first predict which of two feasible exchanges improves delivered answers, with the forecast frozen before the benchmark. A convincing theory of why H fails would be useful, so finish the inexpensive step 111. I would defer expanding that investigation until the exchange above shows that another score could improve the decision.

## The strongest alternative

**The strongest alternative is that better low-bit KV storage removes enough of the apparent dynamic advantage to change the problem again.** This possibility became materially stronger in the final minutes of this review.

At 09:41, E-0195 r14 reported that PM-KVQ's 53.9% at 159 MB beat ordinary static KVarN by 8.2 points but trailed static sign-pattern KVarN's 55.5 by 1.6 points, with interval [−5.9, 2.7]. The nominally unrestricted four-bit arm reached 60.5. The KV researcher appropriately withdrew the earlier general claim of a dynamic advantage.

These are 32K math results with FP16 state and different memory accounting. They cannot settle the 8K hybrid benchmark. They are sufficiently consequential to make a stronger-code comparison mandatory before investing heavily in a joint method. The KV track already has the right next controls in progress, especially A17F and SF (E-0195 r59–r70). Its uninterrupted controls are also important given the earlier restart advantage (`experiments/E-0195/plan.md` steps 1–3c).

The cheapest observation that could change my recommendation is the stronger static code against progressive narrowing with the same code on the 198 puzzles, holding the state fixed. Recompute both schedules from the new codec's bytes. If the static code closes the gap and the proposed exchange also shows little room, move the main study to a longer-output regime with demonstrated residual loss under that code.

There is a second inexpensive capacity check worth doing before building a conversion between two compressed states. The current driver reserves 8,388,608 bytes for the exact KV window (`joint107.py:20,112,178`). One 128-token half of that window represents about 4.19 MB gross, substantially more than the 1.54 MB state exchange. Determine whether one block can be encoded earlier with the existing grouping and bounded workspace, then test the resulting accuracy cost. The original [KIVI residual-length ablation](https://arxiv.org/html/2402.02750v1) found comparable results at residual lengths 32 and 128 in its setting. Its group size and models differ, so the observation motivates a test only. A cheap window reduction could make a wider fixed state feasible and eliminate the need for an elaborate joint switch.

The intellectual contribution remains open. [PM-KVQ already derives progressive narrowing from a final-width memory budget](https://arxiv.org/html/2505.18610v1). The project's strongest opportunity is to establish when the future value of preserving recurrent state exceeds the future value of preserving old KV, and to predict that crossover. The current joint derivation already recognizes that the two error histories differ and that state widths need not decrease monotonically (`process/derivations/joint1/draft1.md`, review 1 and D1–D6). It now needs measured, separate returns on the actual exchange.

## Decision for the next six hours

Read step 112 first. Add the single matched-schedule arm immediately, while the KV track finishes its stronger-code controls. Use an independent second seed on the 198 before treating a promising decomposition as established. These puzzles were selected after observing the reference gap, so reserve fresh items for confirmation.

For speed, freeze a practical threshold before looking at the new arm. I suggest three points on the selected puzzles for deciding whether either component merits further investigation, with paired intervals reported. This is a proposed development threshold, not a charter acceptance criterion. If the intervals remain wide, the result is unresolved.

If the state gain and KV cost are both appreciable, the next original hypothesis is that their relative importance changes across the generation. Test that by comparing an early wider state followed by a conversion to I7 **at the first moment the wider state would otherwise force extra KV narrowing**, against KI and K8. This gives the same KV schedule as KI while preserving the wider early state. It differs from the discarded FP16 schedules in both its cost and its timing. Build it only after the decomposition earns the conversion work.

```review
direction: {next: "Finish step 112 and add I7-early on the 198 long-prompt puzzles, using I7 state with K8's exact KV narrowing schedule. Measure the state benefit and KV opportunity cost separately before designing another joint score.", why: "The existing joint schedules show no aggregate gain, but their net results cannot distinguish two valuable effects cancelling from an exchange with no value. The new G8 plan is much quieter than the wider state already tested. The stronger static KV result also makes the baseline urgent.", evidence: "E-0194 log.md r1175, r1192, r1195, r1218, r1221 and 09:08, 09:31-09:42; plan.md steps 109 and 112. KB 92.0 enforced, JB 91.6, KU 91.3; exact reference about +7 points on 198 puzzles; I7/G8 KL x1000 10.2/3.8. E-0195 r14 PM-KVQ 53.9 vs stronger static KF 55.5 at 159 MB.", test: "Paired K8 minus I7-early measures wider-state benefit, KI minus I7-early measures delayed-KV benefit, and K8 minus KI measures their net exchange. Report natural and enforced correctness, confirm promising effects on a second seed, and check the stronger static versus progressive KV code with state fixed.", cost: "One additional 198-item arm, estimated 0.8-1.5 GPU-hours from steps 109 and 112, plus about 2-4 GPU-hours for paired second-seed confirmation if warranted. Stronger-code port and measured packed peak are separate costs.", decide: "If both components are appreciable, prospectively test G8 to I7 at the first extra KV release and derive a crossover score. If one dominates, adopt the simpler winning allocation. If both are small with adequate precision, move to a longer regime with demonstrated loss under strong KV storage. Treat wide intervals as unresolved."}
blockers: []
```