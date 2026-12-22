# E-0189 plan (for review, before any output)
Question (user): with a 3-bit width added, does GGA+PW close its 7 MB gap? How much of our win was the menu, how much the 32 forced FP16 heads?
## Design: 2 x 2 at equal bytes, plus one codec-matched arm
634 fresh items of E-0187 (88 MATH, 546 Zebra; same prompts, seeds, cap 16,384), same engine, W4, KV K3, PW queue, L40S. Only the 768 widths differ.
| | {2,4,6,8} | + 3 bit |
|---|---|---|
| 32 FP16 heads (GGA+PW rule) | n-G7 | n-G7M3 |
| none (one-stage Eq. 8 DP) | n-DPM4 | n-DB7 |
n = nearest rounding (GGA+PW's own codec). q-G7M3 = the 3-bit GGA+PW plan with our quad dither, against the existing HX1017 + quad rows: same codec,
allocation only. Existing exact-state rows are the ceiling.
## Outcomes (paired item bootstrap 10,000, rng 0, 95 %, pooled; MATH and Zebra shown apart; acc with cap = 0, cap rate, finished-wrong, mean length)
- MENU = n-G7M3 - n-G7. CI lo > 0: 3 bit helps the published rule. CI inside +-3 pp: no effect worth reporting. Else unresolved.
- FP16 = n-DB7 - n-G7M3 (both have 3 bit). CI lo > 0: the forced FP16 heads cost accuracy at 7 MB even with the full menu.
- ALLOC = HX1017q - q-G7M3. CI lo > 0: our allocation wins under one codec against the strengthened baseline.
- Descriptive: n-DPM4 - n-G7, n-DB7 - n-DPM4 and the interaction.
Forecast from Eq. 8 sums (12.6, 11.6, 2.0, 1.9), frozen: MENU small (< 5 pp), FP16 large (> 10 pp).
## What each result changes
From now on G7M3 stands beside published GGA+PW in every 7 MB table. If FP16 is large and MENU small, the earlier +22.7 is reported as "forced FP16 heads do not
fit a 7 MB budget", not as a better cost. If MENU is large, the earlier claims are cut to the G7M3 gap.
## Limits
7 MB is below the budgets the paper reports, so G7 is their rule moved to our budget. Eq. 8 is their cost: DB7 is an allocator change, not our cost model.
HX rows ran before these arms (same engine and GPU type). n-G7M3 is 1,792 B under the cap (nominal-bit search, as the paper's rule).
## Cost
5 arms x ~2 GPU-h = 10 of 14 GPU-h, 3-4 L40S jobs at a time; smoke 2 rows per arm first. No ideas round: the user fixed the comparison; it is a control, not a new method.
## Amendments after review v1 (frozen before any output)
1. "FP16" is renamed RULE GAP: the rows of the 2 x 2 differ in the forced FP16 heads AND in the optimizer. CPU check (code/fixpiv189.py): with G7M3's 32 FP16
   heads fixed, a byte-aware DP reaches Eq. 8 sum 11.38 against 11.63 for the rule's plan (27 heads differ); with G7's heads fixed and the {2,4,6,8} menu it
   returns G7 exactly; a pivot-free DP in nominal bits reaches 1.90 against DB7's 1.87. So in Eq. 8 units about 9.5 of the 9.8 gap goes with the forced heads
   and at most 0.25 with the optimizer. This is by the cost table, not by accuracy; the accuracy claim names "the forced-head rule" with this check beside it.
2. MENU is the response of the whole rule: adding 3 bit also moves 17 of the 32 FP16 heads. Not a fixed-head width effect.
3. Equivalence first: MENU CI inside +-3 pp = NO_EFFECT even when it excludes 0. MATH and Zebra get their own contrasts; the pooled value is 86 % Zebra and is
   never quoted alone.
4. Not taken now: G7M3 on E-0177's 882 MATH pairs. Items and per-item rows of E-0177 are on gs15, which the user asked us not to use for now. So this run does
   NOT decompose the +22.7 itself; it repeats both endpoints (G7, DB7) on fresh items and decomposes that gap.
5. HX1017 carries accuracy-informed layer structure: ALLOC is an allocation gap, not evidence for a cost model.
## Amendments after ideas i1 (Codex, decision angle; before any output)
6. Taken: sixth arm n-F3 = G7's exact 32 FP16 heads, the other 736 heads re-solved with {2,3,4,6,8} under the byte cap (6,998,112 B, Eq. 8 sum 10.92; 57 heads
   differ from G7). F3 - G7 = the width effect at fixed FP16 heads; G7M3 - F3 = reselection (plus the nominal-bit solver). F3 is also the lower-cost baseline.
7. Taken: DOM = RULE GAP - MENU, per task. CI > 0: the forced-head rule is the larger factor; < 0: retired; across 0: attribution unresolved.
8. Not taken: 120 items x 4 seeds (we use 634 fresh items x 1 seed, which already have exact and HX1017 + quad rows); nearest HX1017 (its quad row is the incumbent).
9. Codex's stop: this is a stronger baseline and an attribution, not a cost-model result. Agreed.
Cost now 6 arms, ~12 GPU-h; budget 16.
## Amendments after review v2 (before any output)
10. PRIMARY attribution, per task: RESERVE = n-DB7 - n-F3 (G7's FP16 reservation removed, same byte-aware optimizer and menu) and WIDTH = n-F3 - n-G7;
    they sum to DB7 - G7 exactly. DOMF = RESERVE - WIDTH: CI > 0 reservation dominates, < 0 the width dominates, across 0 unresolved. DOM stays, as the
    operational question about the published procedure. The Eq. 8 optimizer check (0.25) bounds nothing in accuracy (Eq. 8 misorders MATH pairs, E-0169).
