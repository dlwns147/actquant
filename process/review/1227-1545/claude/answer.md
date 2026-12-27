Evidence is in; here is the review.

# Research review 1227-1545

## Recommendation

**Continue Step 157 (the score and the search), as the user ordered at 15:40, but change what its first test must show and where its win is looked for.** Step 156 and the 9B gate and laws keep running beside it.

Three changes, in this order:

1. **Amend kill test 157a before any output so that a pass means something.** As frozen (`plan.md` 1418–1419), a pass needs Spearman of at least .7 over seven schedules and KL(JS)/KL(JK) above 1.
   - Four of the seven schedules are ordered by bits alone: S and K have less than every joint arm, JI is JK with the state lowered sooner and the freed memory left unused, and JC is over the cap.
   - By my own count, a score that only integrates bytes in use ranks them S < K < JI < {JS ≈ JK ≈ JL} < JC, which gives Spearman of about .89 against accuracy. So the Spearman clause passes with no price at all.
   - The whole test then rests on one sign, JS against JK, which the researcher forecasts at 55 %.
   - Step 103 had the right rule and it was not carried over: "Trivial rival: bytes freed alone must be beaten" (`plan.md` 774).
   - The fix costs no extra GPU. Add the bytes-only rival and read the verdict on the equal-memory pairs with accuracy on file: JS/JK +4.5, JL/JK +1.0 open, JR/JK −1.5, JI/JS +0.5, and track kv's read-weighted against oldest-first −0.5.
   - The score should also reproduce two magnitudes: the state going from 8 to 4.4 bit early costs a lot (+13.8 before any KV is lowered, r2072), and lowering old KV costs about 1 point (C − H).

2. **Add a second column in the unit the accuracy records actually move in.** Every joint gain on file is texts that finish in time; texts both arms end are equally right (r2072: 324/318 of 335; F16: 139/138 of 146).
   - Step 114(b) already built the readout on forced texts: summed log-odds of `</think>` at its own place and expected early closes (`plan.md` 869).
   - Freeze it as a column of 157a on the same replays. It is the bridge between "damage" and the observed mechanism, and A2F's law was itself derived from the closing chance.
   - This is not "does not end" used as a score, which the user ruled out on 12-26 02:44. It is the model's own closing probability under a perturbation, a measured quantity that can sit inside the survival-weighted sum (S(s) then depends on the schedule).
   - Say this plainly to the user rather than adopting it silently.

3. **Test additivity explicitly in 157b, and choose the regime for the win before spending the 25 GPU-h.** These are two separate gaps, covered in the next two sections.

## Additivity is the open question, and 157a does not test it

157a replays whole schedules, so it tests the target (KL), not whether unit prices add. The integer program in 157b minimises a sum of unit costs.

The strongest record against a plain sum is step 103. The additive prices G and I ordered KV-for-state exchange pairs 70 % and 77 % right (`read103.txt` 14–15). The signed-sum-squared price S reached 92 % (`log.md` 15:40). Step 103c found the first-order sum saw a fifth of a wide state's damage (`plan.md` 787).

The researcher has already made step 103's price the default for 157, which is right. The missing check is free once both parts exist: the sum of unit fork damages against the whole-schedule replay damage of 157a on the same 32 texts. If the sum misses, the program needs S's form (a quadratic objective), not a linear assignment.

## Where a win can exist

The researcher's own ROOM paragraph is correct (`plan.md` 1413): on N8, JKA 89.8 equals the over-cap ceiling JC 89.8, and JL added +1.0 [−1.8, 3.8]. Three more facts make the room small by construction:

- **Most texts never reach a decision.** Only 153 of 400 JKA texts convert on N8 (`plan.md` 1394), and on F16 the conversion comes at about 15,800 tokens (`plan.md` 1402).
- **The cap cannot be tightened.** It is the floor plan at the limit (2-bit KV, 4.4-bit state), and step 142 showed the state frees at most 0.74 MB below 4.4 bit.
- **Lowering head by head buys little.** By my arithmetic, 7.6 MB is about 1,100 tokens of 3-bit KV, so staged lowering delays the average head by about 550 tokens. The measured dose–response (state lowered at 5.4K / 7.4K / 10.7K / never: 84.0 / 88.0 / 89.0 / 89.8, `log.md` 12:53) puts that at well under 1 point.

So no schedule from any score will show +3 over JKA at the present caps and prompt lengths on the 4B. Building 157b's accuracy arms there would buy an explanation, not a win. Two places can hold a win:

- **The 9B, as a prediction.** No hand-set order exists there. Let the search produce the 9B's schedule from its own forks and survival curve, frozen before any 9B accuracy. Run it against the fixed order (JKA-kind) and KV only. This turns the second model from replication into the test of the method, and it answers the user's "this comes before replication". The 9B arms then wait only for 157b's tables, not for a 4B win.
- **Memory that binds from the first generated token.** See the next section.

## Strongest unmeasured alternative: early binding

The largest effect in the whole record is early state precision: +13.8 to +20.5 before anything is lowered (r2072; N16 `log.md` 11:43). At present it is never a decision, because 8-bit state plus 4-bit KV always fits at the start with prompts of at most 1,323 tokens.

With a long prompt it becomes one. By my ledger arithmetic, once the prompt exceeds roughly the generation limit minus 1,600 tokens, the 8-bit state and a 4-bit prompt cache cannot both fit at token 0. The choice "prompt KV to 3 bit, or state to 4.4 bit" is then real from the start. Step 137 says listed facts are recalled from the KV cache, so demoting prompt blocks should cost more than demoting old reasoning. That is exactly where a fixed "KV first" order could be wrong and a score could differ.

**Cheapest observation:** no new panel. In 157b's fork set, include one unit that is the oldest (prompt) KV blocks and one group of state heads, both lowered at the first generated token, on the longest-prompt calibration texts. That is a few forks inside the 6 GPU-h already budgeted.

- If the state costs several times the prompt KV per byte, the fixed order is right there too. Do not build a long-prompt panel.
- If they are within a factor of about two, or the order reverses, that is the regime for kill test 2 and for the accuracy budget.

I would not buy JC on N16 (about 13 GPU-h): the same forks answer the room question more cheaply.

## Progress

**Six hours (09:45 to 15:45).** The last choice (D1 + D2 + D3) was carried out almost completely and it moved the goal.

| Step | Result | Meaning |
|---|---|---|
| 149 (r2015) | JKA 89.8, K 78.2: +11.5 [7.2, 15.8]; JKA − JK +1.8 [−1.8, 5.2] | The win does not need the hand-made plan |
| 153 (r2072) | JKA − KAr +6.8 [3.0, 10.8]; by value +5.8 [2.2, 9.5] | Joint use beats the corrected fixed state of the same law |
| 148 | JK − JI +4.0 [1.0, 7.0] | Only the state's lowering time differs: the one clean factor |
| 152 | JL − JK +1.0 [−1.8, 3.8] | Timing search on N8 ends |
| 150a (r1941) | JC − JK +1.8 [−1.5, 5.0] | JK is near the over-cap ceiling |
| 147 / 151 (r2014, 13:02) | Fresh items: F4 +4.8, F8 +3.8 [0.8, 7.1], F16 +10.5 [3.5, 18.0] | Sign holds on items never used; puzzles only at F16; fresh maths not shown |
| 144 N16 (r1925) | JK − K +14.2 [9.2, 19.5] | Development items |
| 146p (r2016, r2028, r2029) | Held bytes = ledger, never over the cap | One text each at N4 and N8; N16 not measured |
| 150 (r2076) | KD 59.2, 19 below KV only | A weak rival, correctly told as such |

Limits the researcher has already recorded honestly:
- The unused-text law check failed (r2082: mean absolute b .0339 against a limit of .03, one head), so no mechanism is claimed for step 153.
- The D2 time model failed on its own panel.
- 2611.38968's static cell does not fit these caps.
- The 9B's exact gate is being repeated (r2087).

**Three days.** 12-24: the ranking is who ends. 12-25: the forgetting law reproduces HX1017. 12-26: nine nulls for a joint arm. 12-27 morning: bits separated from forgetting, first joint win. 12-27 afternoon: the win made automatic, confirmed on fresh items and at measured memory.

On the user's acceptance test the 4B is close. What is owed: measured peak at N16, fresh maths, and a second model.

**What the last direction left open.** The score and search. All three reviewers at 09:45, mine included in effect, made the queue conditional on room at N8 or deferred it. The room was absent, so the method question was parked for six hours. The user had asked for it at 03:45 and 03:52 and again at 15:40.

## Root cause

The gate for building the method was "accuracy room on the current panel". The current cap rule and short prompts make the hand order hit the ceiling, so the gate could never open.

The price already on file was not returned to. Step 103's S price was stopped by step 114, whose cause (forgetting moving with width) step 142 removed at 06:09. The researcher says so at `log.md` 15:40.

**The one change:** when a result removes the stated reason a line was stopped, the plan entry of that result lists the stopped lines it reopens. And the method is gated on predicting the equal-memory exchanges on file, not on room at one cap.

## Work bought twice or lost

All small this window, with one shared cause: limits and specs frozen without a dry check against known scales.

- The 9B exact gate limit (0.1) was below the BF16 logit step of 0.125 (r2084, one run).
- Step 149's law limit sat at the reference's own noise (`plan.md` 1359). The JKA parts sent at risk were cancelled and resent (r1946–r1953, at most about 4.5 GPU-h, the actual figure not on file).
- r2078 ran with a wrong row schedule.
- Two grading faults were found late: the N16 maths cut at 16,384 tokens, and string-compared maths answers (15:23). No verdict changed, but every maths number moved.

**The one change:** before freezing a numeric limit, compute the same statistic for the reference against itself and write it beside the limit. The researcher did this by hand for the amended 9B gate.

Slurm L40S start estimates of 12-28/29 forced repeated moves to gs14; no GPU-hours are recorded as lost.

## Uncertainties

- The Spearman of .89 for a bytes-only score and the 550-token staging estimate are my arithmetic from numbers on file, not measured.
- I did not open E-0198's log for this window, partner files p77–p82, or the per-item records.
- I made no new literature search; prior k45 (15:44) is the source for published neighbours and I did not reopen its papers.
- The long-prompt regime is untested on this model. It may be that prompt KV at 3 bit is as cheap as old reasoning KV, in which case the fixed order stands everywhere.

```review
direction: {next: "Continue Step 157, amended: (1) before any 157a output add the bytes-only rival and read the verdict on the equal-memory pairs with accuracy on file (JS/JK, JL/JK, JR/JK, JI/JS, read-weighted vs oldest-first), plus a frozen closing-log-odds column from step 114(b); (2) in 157b compare the sum of unit fork damages with 157a's whole-schedule damage on the same texts, and include forks of prompt KV blocks vs state heads lowered at the first generated token; (3) take the search's schedule to the 9B as a frozen prediction against the fixed order and KV only, rather than seeking +3 over JKA on the 4B's present caps. Step 156 and the 9B gate and laws go on.", why: "The user asked for the score and search (03:45, 03:52, 15:40). At present caps the hand order already equals the over-cap ceiling, so a win needs a regime where the choice is real; and 157a as frozen passes its rank clause without any price, leaving one sign at a 55 % forecast to licence 31 GPU-h.", evidence: "plan.md 1413, 1418-1419, 774, 787, 869, 1394, 1402; read103.txt 14-15 (exchange pairs G 70 %, I 77 %); log.md 15:40 (S 92 %, price never drove an arm); r2015 JKA 89.8 = JC 89.8 (r1941); step 152 JL - JK +1.0 [-1.8, 3.8]; state lowered at 5.4K / 7.4K / 10.7K / never = 84.0 / 88.0 / 89.0 / 89.8; r2072 early lead +13.8 [9.8, 18.2]; 153 of 400 JKA texts convert on N8; my count: bytes-only Spearman about .89 over the seven schedules", test: "157a on the 32 own texts with three frozen columns (KL, sure-token loss, closing log-odds) against the bytes-only rival on the equal-memory pairs; beside it, per-byte fork damage of prompt KV 4 to 3 against state 8 to 4.4 at the first generated token", cost: "157a 3 GPU-h as budgeted (columns and rival add none); the token-0 forks sit inside 157b's 6 GPU-h; the additivity check is free; 9B arms as already budgeted in step 155", decide: "if a column beats bytes-only on the equal-memory pairs and gets JS/JK right then build 157b's tables with that column as the unit (S's quadratic form if the sum misses whole-schedule damage) and freeze the 9B schedule from them; if the token-0 forks put prompt KV within about two times the state per byte, or reversed, then spend the accuracy budget on a long-prompt panel as kill test 2; otherwise (no column beats bytes-only) tell the user that output damage on forced texts does not price lowering times, keep JKA's order as measured, and carry the 9B with the fixed order"}
blockers: []
```
