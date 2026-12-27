# Research review 1227-0945

## Recommendation

**Keep the validation queue running (steps 146–149), and add two things that turn JK from one hand-made schedule into a method: a frozen "time" model of the win, and one over-cap ceiling arm.**

The records now say one thing on four panels: a more precise state with the forgetting held does not make answers more correct, it makes them arrive sooner.

| Panel | Both-ended texts, right | Tokens there (joint / rival) | Ratio |
|---|---|---|---|
| 410 hard, S8L vs AL, seed 1 (`read142t.txt`) | 157 / 157 | 4,387 / 5,316 (median) | 0.83 |
| N4, JS vs K (`plan.md` 1277) | 339 / 339 | 2,302 / 2,704 | 0.85 |
| N8, JK vs K (`read144_b.txt`) | 297 / 294 of 308 | 6,748 / 7,521 | 0.90 |

Under a fixed memory, tokens are bytes, so this is a common unit for state and KV. At the lead's figure of 1 MB = 214 tokens of 2-bit KV, 770 tokens saved is about 3.6 MB. KV precision appears to act the same way: track kv's 4-bit-throughout against lowered KV is level among both-ended texts (130 / 129, `E-0198/log.md` 05:55).

Three steps, in this order:

1. **Freeze a one-factor time model before N16, step 147 and JI are graded (no GPU).** The model: while the state is 8 bit with the law held, the text advances about 1/s times faster (s roughly 0.86–0.91), and at rate 1 after the conversion. My own check on `read144_b.txt`: JK has 143 right by 6,341 tokens and K has 147 by 7,365 (ratio 0.86); JK has 83 by 5,445 and K reaches 83 near 5,950 by interpolation (0.91). Fit s on N8 and write the predicted JK − K on N16, JS − K on F4 and JK − JI. The r1866–r1877, r1880–r1897 and r1898–r1905 outputs are not graded yet, so this prediction can only be made now.
2. **Read where the extra ~770 tokens sit (no GPU).** In the 308 N8 texts both arms ended, find where the final answer first appears in the thinking in each arm. If it appears at the same place and K closes later, the cause is hesitation to close. If it appears later in K, the noisy state solves more slowly. The first makes the closing-chance probe (`plan.md` 158, the one proxy that has predicted free generation, via A2F) the price; the second does not.
3. **Run one ceiling arm, JC, on N8 (two seeds, L40S).** State 8 bit with the held law and never lowered, KV schedule as K, over the cap. JC − JK bounds what any smarter state schedule or queue can add to JK.

## Why this and not only the current course

- **Continuing as planned is right but incomplete.** Steps 146 (peak), 147 (fresh items), N16, 148 (JI) and 149 (JKA / KA) test whether the win is real and survives without the hand-made plan. None of them says what the score and search are, which is what the user asked for at 03:45 and 03:52 (`goal_sources.md` 262–264).
- **JK's order is published advice.** State last is what 2611.38968 recommends (`plan.md` 1303), and prior k44's Claude verdict was STOP on every allocation part. What remains ours is the held law plus the change of state inside a text; a unit that prices both memories would be the method.
- **Ceiling-first is what made this window fast.** S8L (free bytes, 06:09) opened the state side after ten in-cap arms had lost; C − H closed the KV rule line at 08:35. JC is the same move for the queue question.
- **JI alone cannot answer it.** JI separates only the roughly 1,900 tokens between JS's and JK's conversions (`plan.md` 1309). JC measures all the room that is left.
- **The published neighbour does not cover it.** [Lost in Rounding (2611.12127)](https://arxiv.org/abs/2611.12127) shows bf16 state rounding lengthens reasoning, but it stays at 16 bits and prices nothing in tokens or under a cap (abstract opened).

The user said on 12-26 (01:41, 02:44) that output length must not be the axis and that a score needs a mathematical model. The time model is a model, not an ending rule, but it does put length at the centre. Put the three-row table above to the user with that said plainly, rather than adopting it silently.

## Strongest unmeasured alternative

**A free change of the forgetting law on K that buys the same speed-up without any state bits.** 2611.40077 reports 12–19 % shorter thinking from doubled decay (k44), about the size of the 8-bit phase's saving. Against it: the published decay rules cost the puzzles 12.5 points in the 7 MB plan (`log.md` 480, 523), and step 149's KA − K already measures a law change at fixed widths. I would not buy a separate arm; read KA − K as this test. If KA comes within about 3 points of JK, the memory trade is in doubt.

## Progress

**Six hours.** The last choice (D1 + D2) was decided fast and correctly.

- **Room above 4.4 bit exists once the law is held.** S8L − AL is +7.0 [4.6, 9.4] on two seeds (r1796); the same 8 bits without the held law lose (FH 34.1).
- **The downward side was closed by arithmetic.** Below 4.4 bit the state frees at most 0.74 MB (04:13), so no run was needed.
- **First joint win at equal ledger memory.** N4: JS − K +6.0 [2.2, 9.8] (r1832). N8: JK − K +9.8 [5.2, 14.8], JK − JS +4.5 [1.2, 7.8] (r1845). Against PM-KVQ, JK is +16.0 [11.5, 20.8] (`log.md` 09:10).
- **The KV side has little left.** Read-weighted order −0.5 [−4.5, 3.5]; 4 bit throughout against lowered KV on N16 62.0 / 62.5; JR dropped at −1.5 [−4.2, 1.2] (r1878).
- **Two proxies failed cheaply.** Step 141's P1 and P2 fail; step 143 fails (KL to the original is larger for the plan that answers more, 32 of 32 texts).

**Three days.** 12-24 found the ranking is who ends; 12-25 that the law reproduces HX1017; 12-26 gave nine nulls for a state/KV exchange; 12-27 separated bits from forgetting and got the win.

**Goal: still NOT MET.** The comparison is by ledger, not measured peak, and p76 showed step 146 as built measures tensor sizes only (fix taken at 09:04). Fresh items, N16, a second model and the automatic law are owed. 36 of JK's 39 extra N8 answers are texts only one side ended.

**Root cause where it stalled before.** Arms mixed precision with a moving forgetting law, and no free-bytes ceiling was run first. Both are now fixed; the remaining weak link is that the win has no stated cause or unit.

## Work bought twice or lost

- **Arms on different card kinds could not be compared.** H ran on other cards than S and P, so H − P was not quotable and track kv's C − H carried +4.0 before any lowering. K was run again on L40S for N4, N8 and N16 (about 30 parts; my estimate 10–15 GPU-h). It happened because track kv's Slurm jobs took any card. The change: the job script of every arm in a frozen comparison pins the card kind (done by hand since 06:18; make it a check).
- **Two gs14 cards belonging to another user were used** (r1794–r1843 in part), because `sites.md` listed 0–7; corrected at 08:14.
- **Quota stopped an end-rule run at 05:54** and refused one of track kv's; parking fixed it, about half an hour of wall time each.

Nothing else of consequence was missed.

## Uncertainties

- The speed factor is read from both-ended texts, which are a selected set; s may differ on texts that do not end.
- How the gain depends on cap slack is unknown; on 33 shared prompts the lead was gone by 8,192 (p74).
- I did not open the per-item grade files, step 146's outputs or E-0195 to E-0197. I ran no code and opened no other review folder.

```review
direction: {next: "Keep steps 146-149 running. Before N16, step 147 and JI are graded, freeze a one-factor time model (8-bit held-law phase advances about 1/s faster, s fitted on N8) and its predictions for those three; read where the extra ~770 tokens sit in the 308 both-ended N8 texts; run ceiling arm JC on N8 (8-bit held-law state never lowered, K's KV schedule, over the cap).", why: "Every joint gain is earlier ending with both-ended texts equally right, so tokens are a common unit for state and KV; JK's order is published advice, and the user asked for a score and search. JC bounds what any queue can add to JK; JI covers only 1,900 tokens.", evidence: "read142t.txt (157/157 right, 4,387 vs 5,316 tokens); read144_b.txt (JK-K +9.8, both ended 297/294, 6,748 vs 7,521; JK 143 by 6,341 vs K 147 by 7,365); plan.md 1277, 1303, 1309, 1313; r1796, r1832, r1845, r1878; E-0198 log 05:55, 08:35; prior k44; arXiv 2611.12127", test: "JC - JK on N8, two seeds, L40S, natural, right by 12,288, paired; beside it the frozen model's predicted JK-K on N16, JS-K on F4 and JK-JI against the graded values", cost: "model and text reading: no GPU, about 1 h; JC: about 4-5 GPU-h (8 parts x 0.5-0.6 h)", decide: "if the model's predictions fall inside the graded intervals and JC - JK >= +3 with the interval above 0 then build a graded state conversion priced in tokens saved per byte and test it against JK on N8; if the model holds and the upper end of JC - JK is under +3 then JK is near the ceiling: build no queue, state the method as held law plus state last with the token unit as its reason, and spend on peak, fresh items, second model and steps 149/150; otherwise (model misses) keep JK as an empirical arm and look at what differs beyond ending before any score is claimed"}
blockers: []
```
