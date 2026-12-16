```attack
Rival cause: dose, meaning how much of the plan difference was moved. Head property plays no part.

Mechanism. DG82 and DW82 differ in about 230 of 768 heads. The accuracy gap (+5.7) is plausibly roughly additive in the bytes or bit-widths moved. That is a dose effect: every narrowed head adds some damage, and the narrowings add up toward runaway generation (cap-hit 16.9 vs 22.6 %). The candidate's arms split the differing heads by property: slow vs fast decay, layers 0/2/4 vs the rest, and ≥8-bit vs 2-6-bit groups. Each split also splits the dose unevenly:
- Eq. 8 narrows 92-97 heads that it rates as sensitive. These are mostly GDN layers 0, 2 and 4, which are also the slow-decay heads in many hybrids.
- Group-rank agreement is 0.87-0.94 at 2-4 bits, so the large Δwidth sits in those few heads.
- An arm that holds most of the Σ|Δbits| will therefore recover most of the gap, whatever property defines it.

Case. Suppose the slow-decay half of the differing heads carries about 65 % of Σ|Δbits|, and the fast half about 35 %. Then:

| Arm | Predicted R |
|---|---|
| T_slow | ≈0.65 |
| T_fast | ≈0.30 |
| T_L024 | ≈0.6 |
| T_rest | ≈0.3 |
| T_hi | between the two, depending on its share of the dose |
| T_lo | between the two, depending on its share of the dose |

T_slow would pass the persistence win rule (≥0.6 with complement ≤0.3), and T_L024 would pass the layer rule. Teacher-forced JSD of the transplants would barely move, as the record already shows. Persistence is not acting in any of this. The measurements come out as the WIN predicts only because R tracks the share of dose moved.

The stage-0 cross does not remove this rival. It tests the calibration corpus, not dose. The win rule also never reports each arm's share of Σ|Δbits|. Bytes are equal in total, but the moved sets are chosen by property, not by dose.

Separating intervention. Add dose-matched random arms. Draw random subsets of the differing heads with the same Σ|Δbits| (or the same count of narrowed heads) as T_slow, T_L024 and T_hi. Draw them stratified to be uninformative about decay, layer and width. Also run a random-fraction dose curve at 25 %, 50 % and 75 %, with bytes rebalanced inside the moved set exactly as for the other arms.

Expected numbers:
- Dose rival: the random arm matched to T_slow gets R ≈ 0.6 ± 0.25, so T_slow minus random is about 0 within the ±0.25 resolution. The dose curve is linear in the fraction moved.
- Persistence: the random arm matched to T_slow gets R ≈ 0.3, and T_slow minus random is ≥ +0.3.

The same split applies per property: it is supported only if its arm beats its dose-matched random arm, not only its complement.
```
