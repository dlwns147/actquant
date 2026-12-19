# Evidence sheet: G-80, S2 trial. State rounding (quad dither) against the nearest-rounding reference

The sheet has gaps, and the main ones are below. I could not read the per-item rows, the quad paired-case set, an fp32-state score on these manifests, or E-0172's contents. Each gap is marked `unknown` where it matters.

## 1. Goal

**User's words that set it** (`process/goal_sources.md`, G-80, G-81, G-97, G-104, G-99):
- G-80: "단기적으로는 state 및 KV mixed precision 이 각각에서 기존 최신 최선 연구보다 좋은 모델링을 얻는 거임"
- G-81: "그 단기적인 목표로 state mixed precision 모델링이 기존 최신 최선 연구보다 더 좋게 나오는 거고"
- G-97: "같은 비트에서 오차가 덜 쌓이도록 저장 방식 자체를 고치는 것 해도되는데 하드웨어 친화적이어야 됨"
- G-104: "다양한 라운딩 계산 아이디어도 더 시도해봐 프로세스를 밟아도 되고…"
- G-99: "긴입력 태스크는 잠시 미루고 긴출력에 집중"

**Final score** (`goal_card.md`):
- Generated accuracy on MATH + ZebraLogic, 16,384-token cap, two seeds, at equal bytes.
- Capped answers score zero.
- RULER-hard is deferred, so it counts as "not measured".
- Accuracy is the verdict only. It never defines, fits or calibrates the cost (G-89).

**Budget and constraints** (`directives.md` D-151, `CHARTER.md` §5):
- Qwen3.5-4B, W4 awqclipstd, K3 KIVI g128, 128-token chunks.
- State budget about 7 MB, nominally 4.45 bits per value. DB7 is 6,998,368 B.
- At most 64 GPU-h per experiment and 1500 GPU-h in total. The 1500 total was removed 12-11 (`goal_sources.md` line 65), so only the per-experiment cap stands.
- The packed engine must reach at least 6,000 tok/s per RTX PRO 6000.
- The codec change must be hardware-friendly and keep equal measured bytes.
- Stride 1 is rejected, as are 2-bit-base costs, head groups and eviction.

## 2. Strongest existing method, run faithfully

| Method | MATH | ZebraLogic | Setting |
|---|---|---|---|
| **HX1017** (allocation change, nearest rounding) | 66.24 | 78.21 | 930 / 546 items × 2 seeds, same cap and K3 |
| DB7 (Eq. 8 DP, nearest rounding) | 52.15 | 68.41 | same |
| GGA+PW rule (G7) | 26.99 | 19.78 | same |

- HX1017 and G7 numbers come from `process/readings/E-0169-p5/reading.md` line 4. DB7 comes from `experiments/E-0170/results/fin/analysis170.json`.
- Published GGA+PW, STEP+PW and PACE-4/8 were run packed (E-0156, E-0160, E-0164). In E-0156 at 5.79 bits, the Eq. 8 DP scored 73.96 / 88.75, and STEP+PW was −12.50 on MATH against it (`process/readings/E-0156-p3/reading.md`). Those are a different byte budget and manifest.
- Units are accuracy in percent. The paired SE for HX1017 minus DB7 is not in the files I read.

## 3. Deficit and gains

**Quad against the reference.** The reference is quantized DB7 with nearest rounding, not the original model (`readings/E-0170-fin` `does_not_show`). Quad minus nearest:
- MATH: 68.44 vs 52.15, **+16.29 pp, paired SE 1.15**, 95% CI [14.03, 18.49].
- ZebraLogic: 70.70 vs 68.41, **+2.29 pp, SE 1.61**, CI [−0.82, 5.50].
- Source: `experiments/E-0170/results/fin/analysis170.json`.

**Quad against the best arm in hand (HX1017).** MATH is +2.20 pp and ZebraLogic is −7.51 pp. Both the allocation and the codec differ, and no paired SE was recorded (`readings/E-0170-fin` line 16).

**Cap and wrong-finish accounting.**

| Measure | MATH | ZebraLogic |
|---|---|---|
| Cap share, DB7 | 46.45% | 29.85% |
| Cap share, quad | 28.71% | 17.49% |
| Cap change, quad vs DB7 | −17.74 pp | −12.36 pp |
| Finished-but-wrong, quad vs DB7 | +1.45 pp | **+10.07 pp** |
| Finished-item accuracy, DB7 | 97.39% | 97.52% |
| Finished-item accuracy, quad | 96.00% | 85.68% |

- The finished-but-wrong shares are derived, with no joint SE reported.
- The ZebraLogic excess offsets about 81% of the completion gain (`readings/E-0170-fin` lines 6, 27).
- Quad against iid dither: MATH +4.41 (SE 0.94), ZebraLogic +6.04 (SE 1.53). The iid arm loses on ZebraLogic (−3.75, SE 1.51).

**What the reference has that we may not use.**
- The original bf16 model with unmodified state and KV is the true reference.
- An fp32-state score on these 930 / 546 manifests is `unknown`: I found none.
- On other manifests, ZebraLogic rows show 90.0 for fp32 (`readings/E-0161-p1/reading.md`).

**Equal-budget gains.**
- Quad over DB7 at identical state arrays of 55,986,176 bits: MATH +16.29 (SE 1.15) and ZebraLogic +2.29 (SE 1.61).
- Bookkeeping is 800 bits outside the arrays. The count is 32 bits over the planner cap of 55,986,944 and was not reconciled.
- HX1017 over DB7 is +14.09 MATH and +9.80 Zebra. These are my arithmetic from the two scores, with no SE on file.

**Oracles and ceilings** (`readings/E-0170-fin` line 28):
- Correcting every remaining quad cap gives at most +28.71 MATH and +17.49 Zebra.
- Correcting only quad's finished errors gives at most +2.85 MATH and +11.81 Zebra.
- A paired restore oracle on stored rows was proposed but not run.
- These are hindsight bounds, not reachable gains.
- Known ceiling that excludes a useful gain: none found.

**Kernel overhead** (`readings/E-0170-fin` line 8):
- State kernel medians at 256 rows: nearest 21.0 ms, quad 29.6 ms, iid 26.4 ms per step.
- Quad costs about 60 integer operations per 2-bit element per token.
- Single 300 s windows gave 3,648 / 2,768 / 3,553 tok/s for nearest / quad / iid. Workloads differed and there is no SE.
- Every window is below 6,000 tok/s.

## 4. Raw cases

**The quad-versus-nearest case set is unknown.** The per-item rows sit in `experiments/E-0170/results/fin/rows170.jsonl.gz`. My tools cannot decompress it, so I could not draw the 12 pairs. I can supply the rule: all item × seed cells where DB7 is wrong and quad is right, sorted by id. Quad is the existing method against the reference and DB7 is the nearest-rounding reference arm. The rule needs the rows decompressed to run.

**The only readable paired set** is `experiments/E-0169/results/p5/pairs12_169.txt`. It holds 12 MATH pairs, listed in file order with no selection rule I can state. The arms are A1 (= DB7), A1c (= HX1017) and SHAM. These are not quad pairs. The cases where the nearest-rounding arm A1 fails and the other arm does not:

| Item (all mathtrain, algebra) | Outputs and where they part |
|---|---|
| 1026 (gold 10/7) | A1c and SHAM finish with `\boxed{\frac{10}{7}}` at 16,557 and 12,198 characters. A1 reaches the same value mid-trace, then keeps re-checking ("Let's write down the solution steps clearly… One more check") and is capped at 33,230 characters. |
| 1083 (gold 2.33) | A1c finishes with `\boxed{2.33}` at 25,950 characters. A1 reaches 7/3 = 2.33 and then loops on whether the rounding applies to the time or the result, and is capped at 35,730. |
| 1118 (gold 22) | SHAM finishes with `\boxed{22}` at 15,726 characters. A1 reaches 22 and then keeps re-deriving ("Wait, what if the question implies a riddle…"), and is capped at 47,129. |

Opposite direction, where A1 is right and the other arm is wrong: items 1003, 1037 and 1025. In each case the other arm reaches the right answer in its text but is capped at 40–42K characters.

- **Recorded signals there:** the capped flag and the character count. No logits are recorded in this file. In every failure above the answer is reached and the trace never terminates.
- Related stored text: E-0153 p5 reports that extra cap hits at 7 MB are missed stops (`experiments/E-0153/results/probes/p5.md`). I did not open it.

## 5. Where the loss sits

**By task.**
- MATH: quad's gain is almost all cap rescue (cap −17.74, wrong +1.45).
- ZebraLogic: cap −12.36 but wrong +10.07, so only +2.29 net.
- Zebra finished-item accuracy falls from 97.52% to 85.68% under quad.

**By setting.**
- Iid versus quad has opposite signs on ZebraLogic (−3.75 versus +2.29 against DB7).
- Allocation matters as much as codec: HX1017's Zebra of 78.21 beats quad-DB7's 70.70.

**By part of the system.**
- Replay on two-bit heads (491 heads, two captures) cuts state squared error with quad by 23.8 / 29.2% on Zebra and 21.6 / 30.1% on DeepScaleR at writes 255 / 511.
- At write 63 the error instead rises 0.7 / 5%. Dropping the 20 worst baseline heads leaves reductions of 10–15%.

**By length.**
- A0 length bins: 118 / 581 / 184 / 47 (`experiments/E-0169/results/probes/p3.md`).
- No per-bin quad result was recorded. The "length-bin result" is explicitly absent in `does_not_show`.
- Earlier E-0153 p5 and E-0157 treat norm drift on long traces, which I did not open.

**Flat or absent.**
- RULER is not measured.
- The paired transition table (cap / wrong / correct) is not computed.

## 6. Failed attempts and unexplained results

- **Fixed or golden-ratio subtractive dither:** dropped (`goal_card.md` line 6, `scouts/1220-0120-gemini/check/RESULT.md`). I did not open that file.
- **Rank-1 lost-update carry:** failed its frozen gate at 44.6% < 50% and was dropped (E-0169 p1, DEC-1220-a).
- **Conditional reasoning-exit selector:** tied DB7, RS and HX1017 at 869 of 1,024 missing exits (`readings/E-0169-p5` title).
- **Other rows at 7 MB** (`readings/E-0169-p5` line 4):
  - G7 (GGA+PW): 26.99 / 19.78.
  - SHAM: 54.78 / 68.41.
  - RS: 53.55 / 69.32.
- **Eq. 8 as a predictor:** C_w Spearman is 0.681 against Eq. 8's 0.638 at 2K. The ordering gap was never explained (E-0154 p1). Replay Spearman was 0.715 (E-0155 p2).
- **Unexplained:**
  - Quad's magnitude was missed. The frozen forecast was +1–5 pp and the result was +16.29.
  - The ZebraLogic finished-but-wrong rise of 10.07 pp has no mechanism.
  - The oracle (complete packed reference) failed with 116,608 of 118,016 unequal values for quad.
  - The cause of iid's Zebra loss is open.

## 7. Papers

Source: `process/frontier.md` lines 20–30. I did not re-fetch any paper.

**Strongest two**
1. **GGA + PW-S8** (arXiv:2610.39931).
   - It decides the per-head state width.
   - Objective: C(u,b) = (2N_u)⁻¹ Σ_t ‖G^wb ⊙ ΔS^(b)‖²_F, an adjoint-gradient cost with a global DP.
   - Reported gain: Qwen3.5-4B macro 69.83 vs 63.67 (STEP+PW) at 5.784 vs 5.790 bits.
   - Limit: single-write diagonal costs, no cross-write terms.
2. **PACE** (arXiv:2610.29545).
   - It decides the write period and which heads get 8 bits, ranked by E_h ≈ e_h / (1 − a_h^{2dP}).
   - Reported gain: at 6.44 bits, MATH-500 62.6 vs 58.2 (DAMP INT4), with RULER-32K 100 vs 100.

**Closest to the rounding question**
- **LoReS** (arXiv:2611.01864) and **Lost in Rounding** (arXiv:2611.12127).
  - Decision: stochastic or unbiased rounding versus round-to-nearest, plus promotion of slow-decay heads.
  - Objective: a bias argument on propagated error. With unbiased rounding, E‖E_t‖² = Σ E‖ε P‖², while nearest rounding keeps positive cross terms.
  - Reported gain: changing only BF16 rounding on Qwen3.5-9B restored math accuracy from 70.8% to 85.6% and cut cap hits from 223 to 113.
- **Weyl dither** (arXiv:2609.39185).
  - Decision: a deterministic dither schedule.
  - Objective: KL.
  - Reported gain: it beats stochastic rounding in 15 of 15 idealized no-decay settings.

**One recent alternative: LeapQuant** (arXiv:2609.38166).
- It decides a window-boundary compensator: low-rank FP16 tokens plus a quantized residual per 16-token window.
- Reported gain: 78.3 at 4 bits against a 45.0 best baseline (FP32 84.0).
- It was not compared with STEP, DAMP or GGA.

## 8. Frozen before anyone invents

I could only partly verify these against the plan. Where the files do not state a value, it is marked as such.

- **Smallest useful gain:** +2.5 pp accuracy on MATH, paired CI lower bound above 0, with no resolved loss on ZebraLogic. This is the fin brief's margin, from `readings/E-0170-fin` line 3. It has not been frozen for S2 in any file I read.
- **Development units:** the 930 MATH and 546 ZebraLogic items × seeds 162001/162002 (E-0169 p3, `readings/E-0170-fin` line 23). They are no longer fresh: DB7 outcomes, E-0169 and E-0170 all used them.
- **Reserved units:** fresh manifests were built in E-0172 p1 (`experiments/E-0172/report.md`). I only saw its title, so the item counts and whether anyone has read them are unknown.
- **Trial budget:** unknown for S2. The per-experiment cap is 64 GPU-h. E-0170's own run used a 3 GPU-h class budget for the A0 screen (E-0169 p3, 2.43 of 3 GPU-h).
- **Paired SE reachable:** at the 930 / 546 × 2 design, 1.15 pp (MATH) and 1.61 pp (Zebra). These are the SE values observed for quad-vs-DB7.
  - The MATH SE detects the +2.5 margin.
  - The Zebra SE does not resolve changes under about 3 pp.

```evidence
deficit: "quad dither 68.44 / 70.70 vs nearest-rounding DB7 52.15 / 68.41 (MATH / ZebraLogic), +16.29 ± 1.15 and +2.29 ± 1.61, experiments/E-0170/results/fin/analysis170.json. No fp32-state or bf16 score exists on these manifests (unknown). Against the best arm in hand, HX1017 66.24 / 78.21, quad is +2.20 / -7.51 with no paired SE recorded, process/readings/E-0170-fin/reading.md"
equal_budget_gain: "quad over DB7 at identical 55,986,176-bit state arrays: MATH +16.29 ± 1.15, ZebraLogic +2.29 ± 1.61 (cap -17.74 / -12.36 pp, finished-wrong +1.45 / +10.07 pp); bookkeeping 32 bits over the planner cap, unreconciled; experiments/E-0170/results/fin/analysis170.json, process/readings/E-0170-fin/reading.md"
margin: "+2.5 pp accuracy, paired 95% lower bound above 0, no resolved ZebraLogic loss; fin-brief value, not yet frozen for S2 in any file I read"
units: "development: 930 MATH and 546 ZebraLogic items x 2 seeds, shared with E-0169/E-0170 and no longer fresh; paired SE 1.15 / 1.61"
reserved: "unknown: E-0172 p1 fresh manifests exist but I did not open their contents or access history"
budget: "unknown for S2; per-experiment cap 64 GPU-h; engine must reach 6,000 tok/s per GPU and every window measured so far (2,768 to 3,648) is below it"
ceiling: "hindsight bounds only: at most +28.71 pp MATH / +17.49 pp Zebra if every remaining quad cap were fixed, +2.85 / +11.81 if only quad's finished errors were fixed; process/readings/E-0170-fin/reading.md. No known ceiling excludes a useful gain."
```
