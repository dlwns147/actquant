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
