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