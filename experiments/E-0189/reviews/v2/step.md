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


## Ideas round i1 (blind authors' answers)

### decision
# E-0189 — Does 3-bit availability explain the 7 MB advantage?

## 1. Evidence

**Why GGA+PW has no 3-bit option.** Huang et al. inherit STEPQuant’s candidate quantizers. Their @4 and @5 menus are {2,4,6,8}, with 32 FP16 pivots. The preliminary integer allocation determines residual risks, the 32 highest-risk heads become pivots, and a second dynamic program allocates the remaining budget. I found no experimental justification for excluding 3 bits. [GGA, §§4.1 and 5.1](https://arxiv.org/pdf/2610.39931#page=6)

Yao et al. specify the same @4 menu for Qwen3.8-27B and Kimi-Linear-48B-A3B, with 32 FP16 heads and 512 FP16 key rows respectively. Their Qwen allocator also uses dynamic programming. [STEPQuant, Appendix C.2, Table C2](https://arxiv.org/pdf/2609.38169#page=24)

**The published operating point differs materially from ours.** GGA@4+PW-S8 on Qwen3.5-4B consumes 5.784 bits/value, including scales and reserved queues, with BF16 weights. Our 6,998,368-byte cap corresponds to approximately 4.45 bits/value across 768 matrices of 128×128 entries, with W4 AWQ weights. The paper’s evaluation therefore leaves this tighter allocation regime unresolved. [GGA, §5.1 and Table 3](https://arxiv.org/pdf/2610.39931#page=19), `CHARTER.md:87–98`, `facts.md:4–9`.

The four existing plans share the calib152 Eq. 8 table.

| Plan | FP16 heads | 3-bit heads | 2-bit heads | Eq. 8 cost |
|---|---:|---:|---:|---:|
| G7 | 32 | 0 | 659 | 12.63 |
| G7M3 | 32 | 37 | 638 | 11.63 |
| DPM4 | 0 | 0 | 525 | 2.01 |
| DB7 | 0 | 69 | 491 | 1.87 |

Source: `facts.md:4–9`.

Adding 3 bits with pivots closes **9.3% of the original Eq. 8 difference**, calculated as (12.63−11.63)/(12.63−1.87). Removing pivots with the expanded menu accounts for the remaining 90.7%. These are calibration-cost differences. Their accuracy equivalents remain unknown.

The distinction matters because Eq. 8 already misorders important plans. On 930 MATH and 546 ZebraLogic items with two seeds, HX1017 beat DB7 by 14.09 and 9.80 percentage points respectively. Eq. 8’s MATH pair-ordering error was 0.633. `experiments/E-0169/results/probes/p5.md:4–17,25–37`.

## 2. Gap

**Does the two-stage FP16 reservation sacrifice more long-generation accuracy than excluding intermediate integer widths at a tight measured state budget?**

The published procedure entangles two decisions. Adding 3 bits changes the feasible integer assignments and potentially the identities of the 32 heads selected for FP16. Consequently, G7M3−G7 measures the complete menu intervention, including any pivot reselection. It cannot independently identify the benefit of intermediate precision on the original nonpivot heads. [GGA, §4.1](https://arxiv.org/pdf/2610.39931#page=6)

The measured MATH deficit available to close against DB7 is **22.7 pp [17.2, 28.1]** in E-0177. The cheaper E-0156 comparison of 120 items × four seeds found a pivot-free menu benefit of **4.2 pp [0.4, 7.7]**, simultaneous interval [−0.1, 8.4]. ZebraLogic gained 2.5 pp [−2.5, 7.5]. This gives roughly 4–5 pp interval half-width as a planning reference. The corresponding menu benefit with pivots is unknown. `facts.md:10–12`.

The separate E-0169 panel puts G7’s deficit against HX1017 at 39.25 pp MATH and 58.43 pp ZebraLogic. These are observed gaps to close on that panel, not predictions of menu recovery. `experiments/E-0169/results/probes/p5.md:23–31`.

## 3. Hypothesis and decisive measurement

**Hypothesis.** At 7 MB, forcing 32 FP16 assignments consumes enough capacity to leave many consequential heads at 2 bits. Intermediate precision alleviates this constraint only partially. With 3 bits available, removing the reservation reduces the 2-bit population by 147 heads, compared with 21 from adding 3 bits while retaining pivots. I predict that DB7−G7M3 exceeds G7M3−G7 on MATH. `facts.md:6–9`.

**Strongest rival.** A small number of heads crossing from 2 to 3 bits disproportionately restores successful generation. Alternatively, the expanded preliminary menu selects better FP16 pivots. Either mechanism could produce a large accuracy recovery despite the modest Eq. 8 improvement. The observed HX1017 reversal makes proportional transfer from Eq. 8 especially doubtful. `tried.md:35`, `experiments/E-0169/results/probes/p5.md:35–37`.

**Cheapest discriminating test.**

1. Freeze G7, G7M3, DPM4, DB7 and HX1017 before scoring. Compare pivot identities between G7 and G7M3. If different, generate one additional control F3 by retaining G7’s exact 32 pivots and rerunning its second allocation with {2,3,4,6,8} under the same packed byte cap.
2. Use common fresh items and seeds, initially 120 items × four seeds per task following E-0156. Hold W4 AWQ, K3, PW-S8, nearest rounding, sampler and 16,384-token cap fixed. Verify packed bytes, queue reservation, and throughput per arm. Use the same A100 or H200 type throughout and stage within 64 GPU-hours. `CHARTER.md:86–98,115–122`, `user_words.md:101`.
3. Report paired item-clustered simultaneous 95% intervals for accuracy differences, separately by task. Measure the menu effect with pivots (G7M3−G7), without pivots (DB7−DPM4), reservation removal under each menu, and HX1017−G7M3. F3−G7 isolates intermediate-width availability at fixed pivot identities. G7M3−F3 measures reselection. Record cap rates and finished accuracy as diagnostics.
4. Retire the hypothesis if the upper confidence bound for `(DB7−G7M3)−(G7M3−G7)` is below zero. A resolved positive bound supports reservation dominance. An interval spanning zero leaves attribution unresolved.

Use the same-panel contrasts for attribution. Subtracting E-0156’s 4.2 pp directly from E-0177’s 22.7 pp would assume away the menu-by-reservation interaction.

## 4. Decision

**Stop at the measurement.** G7M3 has no recorded accuracy verdict (`question.md:6–7`). The available evidence supports testing the reservation mechanism, but identifies no new per-head criterion that demonstrably corrects a specific wrong decision beyond the existing pivot-free DP. Even a decisive reservation effect would establish a stronger baseline and clarify the earlier win. It would leave the G-80 cost-model contribution open. `gap.md:31–34`, `user_words.md:116,144`.
