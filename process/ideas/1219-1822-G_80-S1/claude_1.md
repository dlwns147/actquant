No first trial has run yet: `before.md` and `result.md` aren't in this folder. So I start from the failures in the records. I opened the raw cases myself, and the G7 and A7 rows match the evidence sheet (e.g. `algebra|866`: G7 capped at 16,384 tokens, A7 finished at 3,820 with value 1).

## What goes wrong first, and where it doesn't

- **The loss shows up as answers that never finish, not as wrong answers.** At 7 MB, items under 4K and at 4–8K are 100% correct for both A and G. The whole gap sits on capped items: +19.5 ± 3.4 pp, with cap rates of 75.8% (G) vs 58.8% (A) (`E-0136/report.md:27`). Some of G7's capped items are easy and A7 finishes them quickly: `algebra|1238`, `|1274`, `|1332`, `|866` all finish in 2,969–3,820 tokens under A7.
- **Most extra cap hits are "found the answer, didn't stop."** In 72–80% of rows that capped only under the worse plan, the right value was already stated, at a median token of about 3.3K. Only 2.8% never reach a conclusion (`E-0153/results/probes/p5.md:30-36`).
- **The flat breakdowns rule out three explanations:**
  - The number of 2-bit heads (r = −0.057).
  - The KV path (replay with K3 on vs off: 0.715 vs 0.713).
  - Horizon length: every attempt that gave long-memory energy more weight lost badly (16K-calibrated Eq. 8 −18.75 pp, window-corrected −8.75 pp, PACE/STEP prices −33 pp with cap rates of 88%).

## C1 — Scale-feedback runaway in a few width-2 heads

**Mechanism.** The codec sets each head's quantizer scale from the stored, already-quantized state. A rounding error therefore enlarges the next scale, which enlarges the next error. Eq. 8 is a linearisation along a fixed reference trajectory: it prices a residual of fixed size times a gradient, so it cannot see this loop. Both stages of the DP leave five heads at width 2 (22/12, 22/16, 22/17, 19/14, 19/15). In those heads the state norm grows geometrically, ×68 to ×314 per 1K tokens. Head 22/16 reaches 4.7×10⁸ (E-0158) and its drift is D = +1.655 per 1K tokens (E-0157). Once a head's state is that corrupted, its layer output is corrupted too, and long generations drift.

**Loop condition:** g_h(b) = a_h·(1 + κ_h·2^(−b)). Here a_h is the head's state decay, κ_h is how strongly the scale responds to the state's own error, and b is the width. The loop runs away when g_h > 1.

**Predicts.** Moving only those five heads from width 2 to 4 costs 5 × (8,192 − 4,096) B ≈ 20.5 KB. That is 0.29% of the 6,998,368 B ledger. C1 predicts this change recovers most of the capped-item loss. C2 predicts almost nothing from it.

**Refuted by.** A screened DB7 (E-0157 plan: 22/16 at width 4, total drift 4.61 → 1.80) scoring no better than DB7 on capped items.

**What it explains, and what it doesn't.**
- Explains: the gap is all on long items; P69HG7 puts 22/16 at width 3 (D 1.115) and gains +7.78 pp over DB7.
- Leaves unexplained:
  - P73HX1017 keeps 22/16 at width 2 (D 1.601, about DB7's 1.655) yet gains +9.17 pp.
  - The shadow-scale oracle removes 99.4% of the growth but has worse output JSD (0.029 vs 0.011).
  - The fast failures on 3K-token items.

**Share:** at most about one third of the DB7–FP32 gap (**guess**). The HX1017 case caps it.

## C2 — The price never sees the stop decision

**Mechanism.** Eq. 8 averages gradient-weighted residual energy over every token of WikiText-2 calibration text. That text contains no "commit and stop" events. What is actually lost here is a rare decision: emitting the stop after a conclusion. That decision is read from particular state directions, and per-token energy prices them like any others. A small drop in the stop probability at each chance to stop compounds over the generation:

P_cap = (1 − p)^n

Here p is the stop probability at each chance, n is the number of chances before the 16,384-token cap, and P_cap is the chance the trace hits the cap. Halving p turns P_cap into roughly √P_cap. Token-averaged JSD barely moves (at about 7.6 bits/value the accuracy gain was +5.8 pp while the JSD difference was +1.0 ± 2.8). This also fits why heavier long-memory weighting lost: it moves bytes toward energy, not toward the stop readout.

**Predicts.** A's 7 MB cap rate of 0.588 gives √0.588 = 0.767, against G's measured 0.758. That means G behaves like A with p halved. This is a one-parameter fit, not a test. The testable consequence follows: on teacher-forced conclusion positions from A or FP32 text, the stop-token log-odds should be about ln 2 ≈ 0.69 nat lower under G7/DB7. C1 predicts no systematic stop-logit gap before the runaway begins.

**Refuted by.** |Δ stop log-odds| < 0.1 nat at those positions, or the "found the answer, didn't stop" share falling below 30% on set A.

**What it explains, and what it doesn't.**
- Explains:
  - The 3K-token items that G7 caps (`1238`, `1274`, `1332`, `866`).
  - p5 class (i), median conclusion at 3.3K.
  - Two fixed positions carrying 82–85% of the |pair score differences| (E-0154 p2).
  - Why the 2-bit head count doesn't matter.
  - Why PACE/STEP raise cap rates to 88%.
- Leaves unexplained: the 17–24% of worse-only capped rows that end with a wrong or no conclusion, and ZebraLogic 6×3 at 3.3%, where search quality may also fail.

**Share:**
- **Measured:** 48.2% [32.3, 61.6] of excess cap hits (E-0153 p5).
- **Derived:** at 7 MB, 0.482 × 17.0 pp of extra caps ≈ 8.2 pp of the 18.3 pp A − G gap, about 45%. The same share for the DB7–FP32 gap is a **guess**, because FP32's cap rate isn't in the records I read.

```causes
causes:
- {id: C1, mechanism: "Codec scales are set from the quantized state, so at width 2 five heads (22/12,22/16,22/17,19/14,19/15) have loop gain a(1+k2^-b)>1 and their norms grow geometrically (22/16 to 4.7e8); Eq. 8 linearises on a fixed trajectory, cannot see the loop, and leaves them at width 2, so long generations drift and cap.", predicts: "Moving only those 5 heads 2->4 bits (5x4,096 B = 20.5 KB, 0.29% of 6,998,368 B) recovers most of the capped-item loss vs DB7; E-0157 screened DB7 beats DB7 on capped items", rival_predicts: "C2: near-zero gain from that move; the stop-logit deficit stays", refuted_by: "screened DB7 (E-0157 plan) <= DB7 on capped MATH items; already contradicted in part by P73HX1017 (+9.17 pp with 22/16 still width 2, D 1.601)", share: "<= ~1/3 of DB7-FP32 gap (guess)"}
- {id: C2, mechanism: "Eq. 8 prices per-token gradient-weighted residual energy on WikiText-2, which has no commit/stop events; the rare stop after a stated conclusion reads specific state directions, and a small drop in per-chance stop probability p compounds as P_cap=(1-p)^n into large cap-rate gains while token JSD barely moves.", predicts: "Teacher-forced at A/FP32 conclusion positions, stop-token log-odds lower under G7/DB7 by ~ln2=0.69 nat (from cap 0.588 -> sqrt=0.767 vs measured 0.758, E-0136)", rival_predicts: "C1: no systematic stop-logit gap before the runaway begins; deficit concentrates past the runaway onset", refuted_by: "|delta stop log-odds| < 0.1 nat at conclusion positions, or the answer-stated-then-capped share < 30% of worse-only capped rows on set A", share: "48.2% [32.3,61.6] of excess cap hits (measured, E-0153 p5); ~8.2 of 18.3 pp A-G at 7 MB (derived); DB7-FP32 share guess"}
```
