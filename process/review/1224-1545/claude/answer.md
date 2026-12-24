# Research review 1224-1545

## Recommendation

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

## What each outcome changes

- **DBX within about 2 points of HC, per task too.** The two causes are sufficient. Widths then matter only through damage, and retention becomes a byte-free dial set by constants. That is a concrete design for the dynamic goal: shrink widths by a damage cost and hold the retention law by constants. Tell the user the cause is solved in this sense and ask to lift the hold on E-0193.
- **DBX well below HC (more than about 3).** A third factor lives in where the rounding noise falls, not in the mean law. The evidence already points there: the same cured law closes 66–67 on the exact state against 51 in the real codec (log 15:25), and making DB7's 84 heads near exact gave +7.5. The missing number is then a noise-placement cost, and A is not it.

Check the realised law of DBX first with `law194.py`, including whether the 61 hoarding heads cross zero at DB7's widths as they do in HC.

## The owed follow-on

The four-cell room table chosen at 09:49 never ran; step 26 replaced only its first cell. HC now answers its state axis at KV 3 bit: HC minus FP16 state is +0.3 [-1.4, 2.1], so 7 MB state costs nothing there. The one cell that prices the 99 MB goal is HC state with KV 2 bit against HC with KV 3 bit, per task. If they agree within 2 points, nothing is left to win at 99 MB and 16K, and the goal should be re-posed at a memory where it binds. W5S cured already equals exact on development maths, so state below 7 MB is a candidate.

## Progress

**Six hours (09:45–15:45).** About 350 runs, with frozen rules and partner corrections taken before output throughout. Throughput is not the problem.

- **First cause, real codec, benchmark.** DB7 at unchanged widths plus the 22 heads' forgetting: MATH +15.9 [6.8, 25.0], ZebraLogic +3.7 [1.3, 6.0] (step 28). The same loss in control heads: -1.0. Twin plans C9u and D9u: +3.3 [1.1, 5.5] (step 35).
- **Second cause, sharpened.** Rounding makes 61 slow heads keep old content about 3.7 % longer than the exact state. Removing only that surplus gives +17.8 [13.2, 22.5] closed (step 42). This is on the exact state with the mean law and maths-like prompts; puzzles are untested.
- **A remedy that works.** HC is the best 7 MB result and level with the FP16 state (step 31: 92.7 against 89.6, +3.2 [1.3, 5.0]). At equal compensation DB7 stays 8.0 [5.7, 10.4] below it, so placement still matters.
- **What failed.** Deliberate forgetting in the 77 slowest heads hurts puzzles at 7 MB, even when limited to the thinking (step 36, ZebraLogic -6.8). The summed-effect rule was refuted on A9/B9, C9 fell 11 short, and F1 failed.

**Three days.** 12-22: read-shaped rounding set the 7 MB record. 12-23: weak writes found and cured for W5S. 12-24: the plan ranking shown to be stopping, then two causes shown by intervention, then a cure reaching FP16.

**Last chosen direction.** D1's test ran and held (steps 16, 20, 28). D2's room table did not run. No blocker: nothing on file shows a running step invalid.

**Root cause of the stall.** Good ideas are found and tests are fast. The weak link is the finish line: "solved" was tied to an accuracy-free plan built by maximising one proxy, and each failure adds another proxy. The interventions at fixed widths have been reliable all day; the constructed plans have not.

## Uncertainties

- HC is one seed, and its speed cost is unmeasured. A second seed and a tok/s figure belong beside DBX.
- The compensation is known in kind. I opened only the abstract of [2610.15709](https://arxiv.org/abs/2610.15709): it describes directional rounding and a low-rank buffer, not per-head constants, so how close the remedies are is unverified.
- [RTAQ 2611.37751](https://arxiv.org/abs/2611.37751), abstract only: it fixes termination experts at higher precision. Its abstract says nothing about answers ended too early, which is F1's failure.
- The 22 heads were found by comparing with HX1017. DBX tests sufficiency, not selection. If it passes, selection becomes a dose question at fixed widths, with HX1017's own dose known to be safe on puzzles.
- Removing all forgetting is not an option at 2 bits: near-full compensation of the old-content loss collapsed HX1017 (E-0191 r155–156, 13.0 closed). No "neutral" arm is proposed.
- I read the plan, the log and RESEARCH.md, not the raw score files behind today's steps. I ran nothing. Cost figures are from the plan's 8 × 0.35 GPU-h per benchmark arm.

```review
direction: {next: "Hold F2. Run DBX = DB7 at unchanged widths + second-pass compensation + HX1017's forgetting in the 22 heads on the 634 benchmark items (end rule), with HC seed 2 and a tok/s figure; let step 43 finish. Then the owed room cell: HC state x KV 2 bit against HC x KV 3 bit, per task.", why: "Both causes are shown by interventions at fixed widths, but their joint sufficiency at DB7's widths is unmeasured; it answers the user's cause question without a new plan. Plans built by maximising the closing effect overshoot (E77, F1), and F2 at best equals uncured HX1017, which HC already beats.", evidence: "E-0194 log: step 28 r307 D22 MATH +15.9, ZebraLogic +3.7; step 31 r337 HC 92.7 vs 89.6 (+3.2 [1.3, 5.0]), FP16 92.4; step 39a DB7v 85.8 vs HC 93.8 (-8.0 [-10.4, -5.7]); step 35 D22 87.7; step 40 F0 89.0, F1 ZebraLogic 76.4 vs 90.1; F0 - S0 +0.5 [-3.0, 3.8]; step 42 KZ +17.8 [13.2, 22.5]; step 30 E77 ZebraLogic 50.5; E-0191 r155-156 collapse", test: "DBX against HC (93.8), DB7v (85.8) and D22 (87.7), paired by item, per task, realised law checked first with law194.py", cost: "2.8 GPU-h for DBX, 2.8 for HC seed 2, 2.8 for the KV 2 bit cell; under an hour of wall time at today's parallelism", decide: "if DBX is within about 2 points of HC pooled and per task then the two causes are sufficient: tell the user, choose widths by damage only, set retention by constants, and ask to lift the E-0193 hold with HC as the state arm; otherwise the third factor is noise placement (the 84 heads' write error, the 51 vs 66-67 gap), so measure that cost and do not build F2 from A"}
blockers: []
```
