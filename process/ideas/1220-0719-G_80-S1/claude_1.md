## Two causes for HX1017 beating DB7 under Eq. 8

There is no `before.md` or `result.md` in this folder, so no first trial ran. I start from the failures instead.

### What goes wrong first, and what the flat breakdowns rule out
- **All of the loss is in failing to stop.** On MATH, HX1017 has 14.78 pp fewer capped answers than DB7 and 0.69 pp more wrong finished ones. On ZebraLogic it has 9.71 pp fewer caps. Accuracy among finished answers is flat (97.39 vs 96.93 %; 97.52 vs 97.94 %). So the method does not lose correct reasoning; it loses the exit.
- **The raw cases are missed stops.** In `algebra|1026` and `algebra|1083`, DB7 reaches the right answer ("10/7 is the correct answer", "2.33") and keeps re-checking until the cap. The reverse cases `1003` and `1037` (HX1017 caps, DB7 finishes) show the plan changes the chance of exiting, not one fixed set of items. E-0153 found that capped rows with a correct conclusion already written account for 48.2 % of a similar cap gap.
- **Ruled out:**
  - **The drifting head.** Layer 22 head 16 is at 2 bits in both plans, with slopes 1.655 and 1.601.
  - **The KV price.** K3 versus clean Eq. 8 pricing moved Spearman by only +0.045 / −0.005.
  - **Very long outputs only.** The gain is already 11.4 pp in the 2–4K bin and 15.0 pp at 4–8K.
  - **ZebraLogic grids up to 2×4.** These are at ceiling.
- **Only free-running history told the two plans apart.** Eq. 8 sums along a teacher trajectory and ranks DB7 first. The selector conditioned on the teacher midpoint ties DB7 and HX1017 at 869/1,024. Only the empty-history selector, which generates freely from the prompt, separated them: 88.09 vs 91.31 % missing exits, a 3.22 pp interaction. On 15 role pairs, Eq. 8 orders 63.3 % wrong on MATH, worse than the prior-only order at 23.3 %.

### C1: Eq. 8 assumes the wrong rate at which error falls with width
**Mechanism.** Eq. 8 prices head h at width b by its squared one-step writeback residual, which scales like a step² ∝ 4^−b law. The dynamic program then trades bits between heads by comparing those priced drops. The realized error falls much more slowly:

| Bit step | Eq. 8 priced drop (ln units per bit) | Realized drop, same head across plans (ln units per bit) |
|---|---|---|
| 2→3 | 1.03 | 0.56 |
| 3→4 | 1.58 | 0.45 |
| 4→6 | 1.47 | 0.62 |
| 6→8 | 1.41 | 0.65 |

Sources: E-0157 `width_law.md`. E-0166 shows why: at high width a width-independent fp8 queue error is the floor, and at 2 bits 99.8 % of token updates are smaller than one quantizer step and get re-rounded. Wherever widths differ, the dynamic program overpays for extra bits and misjudges which heads to downgrade.

**Predicted number (derived).** If HX1017's extra Eq. 8 cost comes from width differences priced at about 1.3 ln/bit, while the realized rate is about 0.55, re-pricing shrinks the log cost ratio by 0.55/1.3 ≈ 0.42:
- ln 2.88 = 1.058
- 1.058 × 0.42 = 0.45
- e^0.45 ≈ **1.6**

So C1 predicts HX1017 still costs about 1.6× DB7: it shrinks the misprice but cannot reverse the order. C2 predicts a ratio below 1.
**Refuted by:** a per-head first-power re-pricing of both plan files (E-0157 stat npz, E-0167 code) that leaves the ratio at 2 or more, or that falls below 1 (then width response alone would explain it).
**Explains:** part of the 63 % Eq. 8 ordering error, and why the E-0167 first-power price moves 144 heads.
**Leaves unexplained:** why the loss shows up as non-stopping, the midpoint tie, and E-0154. There, live C_w, which already has a flat width curve (0.36/0.08/0.41/0.51), reached only Spearman 0.681 against 0.638 for Eq. 8. It still misordered 9 of the same 12 large-gap pairs. That record already weakens C1.
**Share:** at most about a third of the deficit (guess).

### C2: Eq. 8 is measured on the teacher's trajectory, but accuracy is lost on the plan's own trajectory
**Mechanism.** Eq. 8 and every forced-text criterion (replay distance, C_w, the midpoint selector) evaluate head errors on states reached under bf16 or teacher history. Under free generation, a plan's state errors change which tokens are sampled. That changes the history, which changes the later state and the chance of an exit. Write H(p) for the per-token exit hazard under plan p on its own trajectory, and P(cap) ≈ exp(−Σ_t H_t(p)) over a 16K horizon. The harm a head causes depends on which histories the plan visits. A teacher trajectory fixes those histories and so removes exactly this term. That is why the midpoint selector tied the two plans and the empty-history selector did not. The remedy keeps the same per-head decision and the same marginal costs, but evaluates them on the plan's own free-running calibration rollouts (DeepScaleR, no benchmark). The plan and its rollouts are iterated until they agree.

**Predicted number.** Eq. 8 recomputed on each plan's own DeepScaleR rollouts gives an HX1017/DB7 ratio **below 1**, against 2.88 on teacher trajectories. C1 predicts about 1.6.
A second check: forced-text criteria should all plateau at Spearman about 0.64–0.72 whatever their price function. Measured: Eq. 8 0.638, C_w 0.681, K3 replay 0.715. Replay selection gained only +1.40 pp.
**Refuted by:** an on-policy Eq. 8 ratio of 2 or more. Or: the 512 × 2 selector rows showing the +3.22 pp interaction is within 2 SE of zero, or concentrated only among teacher traces that capped (311/512).
**Explains:**
- `1026` and `1083`: correct answer reached, then no exit.
- `1003` and `1037`: the reverse direction, because the hazard is stochastic per item.
- The flat finished-answer accuracy.
- The gain in every length bin.
- The midpoint tie together with the empty-history separation.

**Leaves unexplained:** which heads carry the exit hazard. That E-0154's misordered pairs differ in which layers keep precision is a hint, not a test. It also leaves unexplained why HX1017 adds 0.69 pp of wrong finishes on MATH.
**Share:** the measured cap share is 14.78 of 14.09 pp and 9.71 of 9.80 pp; the causal attribution of that to own-trajectory history is a guess.

Needs the user: none. Both remedies keep per-head widths, the codec and the byte cap.

```causes
causes:
- {id: C1, mechanism: "Eq. 8 prices each head's width by squared one-step residual (~4^-b, 1.03-1.58 ln/bit) while realized long-run state error falls 0.45-0.65 ln/bit (fp8 queue floor, sub-step re-rounding); the DP's bit trades are mis-sized and misorder plans that differ in width spread", predicts: "per-head first-power re-pricing of DB7 vs HX1017 plan files gives HX1017/DB7 cost ratio ~1.6 (ln2.88=1.058 x 0.55/1.3), not <1; E-0157 width_law.md, E-0166", rival_predicts: "C2: teacher-trajectory re-pricing of any width law keeps HX1017 costlier; only own-trajectory pricing gives ratio <1", refuted_by: "re-priced ratio >=2 (no effect) or <1 (C1 alone suffices); already weakened by E-0154 p2: flat-curve C_w still misorders 9/12 large-gap pairs", share: "<= ~1/3 of 14.09/9.80 pp (guess)"}
- {id: C2, mechanism: "Eq. 8 sums head errors along a teacher trajectory; accuracy is lost through exit hazard on the plan's own free-running trajectory, where state errors change the history that later errors act on; teacher conditioning erases this (midpoint selector tie 869/869) while empty-history rollouts separate plans (88.09 vs 91.31% missing exits)", predicts: "Eq. 8 recomputed on each plan's own DeepScaleR rollouts ranks HX1017 below DB7 (ratio <1 vs 2.88 on teacher traces); forced-text criteria plateau at Spearman 0.64-0.72 (measured 0.638/0.681/0.715)", rival_predicts: "C1: ratio ~1.6 with same trajectories; a flat-width-law forced criterion should beat Eq. 8 clearly", refuted_by: "on-policy Eq. 8 ratio >=2, or E-0169 p2 selector rows give HX1017-DB7 history interaction (+3.22 pp) within 2 paired SE of 0 or confined to the 311 capped teacher traces", share: "deficit sits in caps: 14.78 of 14.09 pp MATH, 9.71 of 9.80 pp ZebraLogic (measured); attribution of those caps to own-trajectory history (guess)"}
```
