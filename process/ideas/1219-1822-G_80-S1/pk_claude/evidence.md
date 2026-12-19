# G-80 S1 evidence sheet

## 1. Goal

- G-80 — “단기적으로는 state 및 KV mixed precision 이 각각에서 기존 최신 최선 연구보다 좋은 모델링을 얻는 거임”
- G-81 — “그 단기적인 목표로 state mixed precision 모델링이 기존 최신 최선 연구보다 더 좋게 나오는 거고”
- G-85 — “아니 모델링을 했으면 예측이 잘되는지를 확인을 해야지”
- G-87 — “내가 JSD 를 제안하긴 했지만 JSD 를 꼭 써야하나? 모델링에 의해 더 좋은게 있으면 그걸 써도 되는데”
- G-89 — “그니까 정답률 자체를 쓰면 벤치마크에 너무 종속적이 잖아”
- G-90 — “그니까 양자화 뿐만 아니라 적용할수 있는 모든 분야의 연구 같은데서 가져와볼만한 모델링을 제안하면안되나? quant 쪽만 보지말고”
- G-94 — “왜 모델링안하냐고”

Source for all quotes: `user_words.md`.

**Cycle verdict.** State modeling comes first. The trial scores pairwise plan-ordering errors and simultaneous item-clustered 95% accuracy contrasts, with retrieval alongside MATH and ZebraLogic. The broader hybrid criterion is a paired accuracy win at equal measured runtime memory over the best static split and KIVI g128, GGA+PW and PM-KVQ, with no long-input loss. `goal.md`, `CHARTER.md` §1.1.

**Trial controls.** Qwen3.5-4B, fixed actquant asymmetric-clipped AWQ W4, fixed K3 g128 KV, per-head PW-S8 state, real 128-token cache path and bf16 teacher. Run the published two-stage G7 first, then DB7 and the two selected remedies at the same state cap. Use one trial with disjoint calibration and verdict manifests. Lock the plans and rival forecasts before scoring. Accuracy is a verdict only. The brief excludes equivalents of live \(C_w\), fitted width laws and verdict-dependent designs. Two blind authors and a referee review distinct remedies, proofs, assumptions, nearest prior work and attainable improvement before selection. `goal.md`, `directives.md` D-151/D-152, `user_words.md` G-85/G-89.

**Limits.** The experiment cap is 64 GPU-h. D-151 lists 1,500 GPU-h total, while the December 11 user record says the aggregate cap was removed. The per-experiment cap is explicit in both. Serving requires codec-oracle parity and ≥6,000 generated tok/s per RTX PRO 6000. MATH and ZebraLogic use the 16,384-token generation limit. D-151 excludes generation shortening, eviction, memory capping, stride 1, 2-bit-base costs and head-group allocation. Long-input evaluation is separate. `directives.md`, `CHARTER.md` §§1.1, 5 and 9, `user_words.md` December 11.

## 2. Strongest existing method

**Published baseline:** GGA+PW-S8, with two-stage head allocation and FP16 pivots. **Local incumbent:** DB7, the clean 2K Eq. 8 per-head DP. Both have archived K3 accuracy. A faithful packed verdict on the specified real cache path is **not run**. E-0163 p2 resolved the same-tile recompute discrepancy, but the chunk-to-decode transition retained one unexplained code in each of DB7, G7 and plan d. On ZebraLogic item `30945`, layer 5, decode step 11, head 19 at width 2, the packed code was −3 and the frozen reference code −1 from identical tiles and factors. G7 also has unclassified FP16 pivot differences. `experiments/E-0159/report.md`, `experiments/E-0163/report.md`, `experiments/E-0164/report.md`.

| Scored setting | Existing method and accuracy | Paired contrast, pp ± item SE |
|---|---|---|
| K3 archive, nominal 4.45 bits/value, 120 MATH items × 4 seeds | G7k3 22.92%, DB7/P138A 46.67% | DB7 − G7 **+23.75 ± 2.69** |
| bf16 KV, nominal 4.45 bits/value, 120 fresh items × 2 seeds | GGA 24.2% MATH and 0.0% ZebraLogic. Historical DP A 40.4% and 3.3% | A − GGA **+16.2 ± 2.9**, **+3.3 ± 1.4** |
| K3, nominal 5.79 bits/value, 120 items × 4 seeds per task | GGA 72.50% MATH and 85.21% ZebraLogic. DP 73.96% and 88.75% | GGA − DP **−1.46 ± 2.08**, **−3.54 ± 1.55** |
| K3, nominal 6.44 bits/value, same panel | GGA 76.25% MATH and 91.04% ZebraLogic. DP 74.17% and 88.12% | GGA − DP **+2.08 ± 1.55**, **+2.92 ± 1.41** |

The reported SEs are for the contrasts. Standalone arm SEs are unknown. Faithful matched-peak PACE and STEP verdicts are also unknown. E-0156 used a decoded-state runner and formula-priced storage. PACE used FP32 scales and different prompt handling, and STEP had residual codec disagreement. `experiments/E-0153/results/p2_pairs_oriented.csv` rows 116 and 201, `experiments/E-0138/report.md`, `experiments/E-0136/report.md`, `experiments/E-0156/results/ana156p3_s0123.json`, `process/readings/E-0156-p3/reading.md`.

## 3. Deficit

The reference retains **32-bit recurrent state** while keeping AWQ W4 and K3 g128 KV. The 4.45-bit plan’s state ledger is 6,998,368 B, including codec overhead. The bf16 teacher is a separate reference for calibration and replay. `process/readings/E-0156-p3/reading.md`, `experiments/E-0159/report.md`, `goal.md`.

| Nominal resident bits/value | MATH DP vs FP32 state | MATH deficit, pp ± SE | ZebraLogic DP vs FP32 state | ZebraLogic deficit, pp ± SE |
|---|---:|---:|---:|---:|
| 4.45 | 44.58% vs 75.21% | −30.62 ± 3.26 | 22.92% vs 90.00% | −67.08 ± 3.08 |
| 5.79 | 73.96% vs 75.21% | −1.25 ± 1.86 | 88.75% vs 90.00% | −1.25 ± 1.38 |
| 6.44 | 74.17% vs 75.21% | −1.04 ± 1.67 | 88.12% vs 90.00% | −1.88 ± 1.50 |

Each E-0156 row has 120 items × 4 seeds per task and arm. Only the 4.45-bit deficits were resolved. G7 is absent at 4.45 bits on these items. A separate K3 archive records **G7k3 23.02% vs FP32-state F3 77.50%, −54.48 ± 3.13 pp**, on 960 matched MATH cells from 120 items. `process/readings/E-0156-p3/reading.md`, `experiments/E-0153/results/p2_pairs_oriented.csv` row 51.

**Equal-budget gains.** In the K3 archive, DB7 gained **23.75 ± 2.69 pp** over G7 on 480 MATH cells. P73HX1017 gained **9.17 ± 2.17 pp** over DB7 on those cells, with 512 B of state slack. P69HG7 gained **7.78 ± 1.56 pp** over DB7 on 1,440 matched cells under the archive’s 0.2% state-byte matching rule. These are scored-path results. The bf16-KV 4.45-bit historical DP gains over GGA were **+16.2 ± 2.9 pp** on fresh MATH and **+3.3 ± 1.4 pp** on ZebraLogic. At 5.79 bits the ZebraLogic DP gain of **3.54 ± 1.55 pp** narrowly cleared E-0156’s simultaneous interval, [0.03, 7.05]. `experiments/E-0153/results/p2_pairs_oriented.csv` rows 201, 415 and 417, `experiments/E-0159/report.md`, `experiments/E-0136/report.md`, `process/readings/E-0156-p3/reading.md`.

**Complete-plan ordering.** On 21 locked plans, 210 pairs and 480 common MATH item-seed cells, clean Eq. 8 2K scored **0.638** Spearman [0.436, 0.795], live \(C_w\) **0.681** [0.474, 0.816], and K3-on replay distance **0.715** [0.536, 0.895]. Paired gains over Eq. 8 were **+0.043** [−0.070, +0.126] and **+0.077** [−0.146, +0.357], respectively. Both were unresolved. Replay NLL scored 0.721, also unresolved. The \(C_w\) record discloses one stream-0 accuracy read during a code check before the final four-stream freeze. `experiments/E-0153/results/probes/p4.md`, `experiments/E-0154/results/probes/p1.md`, `experiments/E-0155/results/probes/p2.md`.

**Oracle and ceiling.** The FP32-shadow scale oracle removed 99.4% of the log-norm growth at head 22/16. Its direction error was 0.71 vs 0.41 and output JSD 0.029 vs 0.011. Accuracy gain is unknown. The archive’s hindsight order scored 0.956 when fitted on 60 items and scored on the other 60. Its noiseless-score extrapolation is 0.989. The implied headroom over Eq. 8 is 0.32–0.35, against a detectable gain of about 0.26–0.27. In the 45 pairs without Eq. 8-built plans, even a perfect simulated score reached detection probability 0.77. No hard accuracy ceiling excluding useful gains is known. `experiments/E-0158/report.md`, `experiments/E-0153/results/probes/p4.md`, `process/readings/E-0156-p3/reading.md`.

## 4. Raw cases

**Item-level records.** The generated text for the E-0156 DB7–FP32 pairs is unknown from the available records. The 12 cases below document the historical GGA loss against the equal-state-budget DP on bf16 KV. Rule applied here: join E-0136 p3 seed-0 MATH records by item ID, keep G7 score 0 and A7 score 1, sort IDs lexicographically, take the first 12. Every G7 row capped at 16,384 generated tokens and every A7 row finished. Generated answer snippets are unknown for both arms. The gold column comes from the input manifest.

| ID | Prompt, shortened | Gold | Input tokens | G7 / A7 generated tokens |
|---|---|---:|---:|---:|
| `mathtrain\|algebra\|1082` | Find \(t\) from a polynomial product identity | −6 | 89 | 16,384 / 11,769 |
| `mathtrain\|algebra\|1238` | Simplify \(2x+3x^2+1-(6-2x-3x^2)\) | \(6x^2+4x-5\) | 56 | 16,384 / 3,168 |
| `mathtrain\|algebra\|1274` | Radius of \(x^2+y^2-6.5=x+3y\) | 3 | 87 | 16,384 / 2,969 |
| `mathtrain\|algebra\|1325` | Solve \(\lfloor x\rfloor x=70\) for positive \(x\) | 8.75 | 59 | 16,384 / 10,750 |
| `mathtrain\|algebra\|1332` | Burger price from two burger-and-soda bills | 80 cents | 66 | 16,384 / 3,098 |
| `mathtrain\|algebra\|866` | Minimum of \(x^2+8x\) | −16 | 44 | 16,384 / 3,820 |
| `mathtrain\|counting_and_probability\|223` | Count positive multiples of 7 under 1,000 ending in 3 | 14 | 52 | 16,384 / 14,979 |
| `mathtrain\|counting_and_probability\|291` | Exactly three greens in six draws with replacement from seven green and three purple marbles | 0.185 | 102 | 16,384 / 6,923 |
| `mathtrain\|counting_and_probability\|515` | Three fair dice sum to 18 | \(1/216\) | 63 | 16,384 / 7,053 |
| `mathtrain\|geometry\|638` | Area enclosed by two given lines and the \(y\)-axis | 40 | 70 | 16,384 / 10,452 |
| `mathtrain\|geometry\|832` | Volume of a pyramid with a \(6\times8\) base and four apex edges of length 13 | 192 | 70 | 16,384 / 11,550 |
| `mathtrain\|intermediate_algebra\|329` | Minimum of \((x+8)/\sqrt{x-1}\) for \(x>1\) | 6 | 58 | 16,384 / 4,849 |

Full paths: [input manifest](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0136/results/p3/fresh120b.json), [G7 scored rows](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0136/results/acc3/pu_math_G7_unc_k0.jsonl), [A7 scored rows](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0136/results/acc3/pu_math_A7_unc_k0.jsonl). The score rows point to `acc3/math_G7_unc_k0_pm.jsonl` and `acc3/math_A7_unc_k0_pm.jsonl` as generation sources.

**Plan-ordering records.** All 12 archived pairs with \(|A-B|\ge10\) pp whose live \(C_w\) sign was wrong, in the record’s order. Input is the two locked, approximately 4.45-bit state plans under K3. Verdict is sampled MATH accuracy on the same 480 cells. The score columns give cost(B) − cost(A), so positive predicts A wins. Replay uses forced tokens. These are plan-level observations.

| A / B | Accuracy A − B, pp | Eq. 8 2K | Live \(C_w\) | K3 replay distance |
|---|---:|---:|---:|---:|
| P73HX0 / P73HX1017 | −23.33 | +0.143 | +0.377 | −0.000683 |
| P69HG7 / P73HX0 | +21.04 | −1.119 | −0.481 | +0.001279 |
| P73HX1017 / P138B | +17.92 | −3.391 | −0.347 | +0.000609 |
| P69H7 / P73HX1017 | −17.92 | +0.165 | +0.872 | −0.001327 |
| P69HG7 / P138B | +15.63 | −4.367 | −0.451 | +0.001205 |
| P69H7 / P69HG7 | −15.63 | +1.141 | +0.977 | −0.001924 |
| P50D7 / P73HX1017 | −15.21 | +3.376 | +0.537 | −0.000461 |
| P138A / P73HX0 | +14.17 | +3.373 | −0.189 | +0.000533 |
| P50D7 / P69HG7 | −12.92 | +4.351 | +0.642 | −0.001058 |
| P56GC7 / P138C | −11.25 | −0.230 | +1.532 | −0.011124 |
| P52DGB7 / P73HX0 | +11.04 | +2.294 | −0.592 | −0.000064 |
| P54DGC7 / P56GC7 | +11.04 | −13.024 | −3.151 | +0.007303 |

Eq. 8 gets 3 of 12 signs right and K3-on replay gets 11. Full paths: [locked inputs and verdict cells](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0153/results/p4_rule.json), [live score signals](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0154/results/p2_result.json), [replay and Eq. 8 signals](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0155/results/p2_scored.json:123).

## 5. Where the loss sits

| Factor | Recorded breakdown | Source |
|---|---|---|
| Task and rate | At 4.45 bits the FP32 gap is 30.62 pp on MATH and 67.08 pp on ZebraLogic. At 5.79 and 6.44 bits the gaps are 1.04–1.88 pp with SEs of 1.38–1.86 pp. At roughly 3.8 bits, historical bf16-KV MATH A/G scored 12.5%/11.2%. At roughly 7.6 bits, fresh MATH A − G was +2.2 ± 1.8 pp and ZebraLogic −1.2 ± 3.2 pp. | `process/readings/E-0156-p3/reading.md`, `experiments/E-0136/report.md` |
| ZebraLogic grid | FP32 / DB7 exact-match accuracy is 94.6 / 42.0 on 3×5, 93.9 / 24.2 on 3×6, 88.8 / 23.3 on 5×3 and 82.5 / 3.3 on 6×3. FP32 K3 cap hits are 50–95% on grids with both dimensions 4–6. | `experiments/E-0162/results/probes/p1.md`, `experiments/E-0162/report.md` |
| Generated length | At 4.45 bits with bf16 KV, both A and G scored 100% on the 7 MATH items under 4K and the 13 at 4–8K. On the 100 capped items, A scored 28.5% vs G 9.0%, **+19.5 ± 3.4 pp**. At roughly 7.6 bits, the capped and 8–16K contrasts were +4.2 ± 3.8 and +2.2 ± 2.2 pp. | `experiments/E-0136/report.md` |
| Cap hits and final answers | At 4.45 bits, MATH/Zebra cap rates were 54.8%/73.3% for DB7, 88.3%/99.8% for STEP price and 87.9%/100% for PACE price. Uncapped wrong answers were slightly less common with both transplanted prices. In the locked 7 MB archive, correct conclusions in capped rows accounted for 48.2% [32.3, 61.6] of the excess cap hits over 156 significant pairs. A strict boxed-answer detector gave 7.2% [3.9, 10.7]. | `process/readings/E-0156-p3/reading.md`, `experiments/E-0153/results/probes/p5.md` |
| Pair gap size | \(C_w\) / Eq. 8 sign agreement for gaps 0–2, 2–6, 6–15 and 15+ pp was 0.57/0.62, 0.56/0.69, 0.78/0.79 and 0.90/0.82. Overall, Eq. 8 was 0.762 and K3 replay 0.857. On the 109 pairs with gaps ≥10 pp, they were 0.835 and 0.917. | `experiments/E-0154/results/probes/p1.md`, `experiments/E-0155/results/probes/p2.md` |
| Pair construction | \(C_w\) / Eq. 8 Spearman was 0.618/0.652 when both plans were Eq. 8-built, 0.683/0.574 when one was, and 0.628/0.684 when neither was. Pair-specific and common-cell accuracy differences correlated 0.999, with zero sign flips. The count of 2-bit heads correlated −0.057 with accuracy differences across all pairs. | `experiments/E-0154/results/probes/p1.md`, `experiments/E-0153/results/probes/p4.md` |
| Layers, streams and token positions | Layers 0–5 / 6–11 / 12–17 / 18–23 contributed 60/15/11/14% of \(C_w\), versus 2/8/14/76% of unweighted cost. Single-stream \(C_w\) Spearman was 0.651/0.726/0.683/0.586, with Spearman–Brown reliability 0.927. Two fixed positions per stream contributed 82–85% of absolute pair score differences, and removing them flipped 2/12 wrong signs and 3/97 right signs. | `experiments/E-0154/results/probes/p1.md`, `experiments/E-0154/results/probes/p2.md` |
| KV path and replay | Replay distance Spearman was 0.715 with K3 and 0.713 with K3 off. The two plan rankings correlated 0.997. Replay half-split reliability was 0.993, with accuracy Spearman 0.714 in each half. Repricing Eq. 8 under K3 changed 4.2% and 3.3% of head widths across two draws, versus 7.9% between clean draws. | `experiments/E-0155/results/probes/p2.md`, `process/readings/E-0144-p2/reading.md` |
| State heads and width | Five of 768 heads had norm ratio above 2 in the scale-feedback test, at 22/12, 22/16, 22/17, 19/14 and 19/15. Head 22/16 reached \(4.7\times10^8\). Forced-text drift statistics correlated 0.98–0.99 between plans. In the separate width test, own-rounding log error fell by 0.84, 1.21, 1.37 and 1.39 per bit for 2→3, 3→4, 4→6 and 6→8. The full-codec slopes were 0.39, 0.44, 0.42 and 0.17, with an FP8 queue floor. | `experiments/E-0157/report.md`, `experiments/E-0158/report.md`, `experiments/E-0166/report.md` |

## 6. Failed or unresolved attempts

| Change | Result | File |
|---|---|---|
| Window-corrected Eq. 8, and Eq. 8 calibrated on 24 non-benchmark 16K traces | MATH 37.92% and 27.92% vs DB7 46.67%. Differences −8.75 ± 2.04 and −18.75 ± 2.62 pp. Cap rates 59.8% and 68.3% vs 50.8%. | `experiments/E-0138/report.md` |
| Remove the 3-bit option from Eq. 8 at 4.45 bits | −4.17 ± 1.87 pp MATH and −2.50 ± 2.58 ZebraLogic vs DB7. Both simultaneous intervals include zero. | `process/readings/E-0156-p3/reading.md` |
| Transplant STEP and PACE prices into the 4.45-bit PW-S8 DP | STEP −32.92 ± 3.41 pp MATH and −22.92 ± 2.87 ZebraLogic. PACE −32.71 ± 3.23 and −22.92 ± 2.87 pp. | `process/readings/E-0156-p3/reading.md` |
| STEP+PW at 5.79 bits and PACE-4/8 at 6.44 bits | STEP −12.50 ± 2.34 pp MATH and −19.58 ± 2.48 ZebraLogic. PACE −10.00 ± 1.88 and −7.29 ± 2.05 pp. Both were scored-path adaptations. | `process/readings/E-0156-p3/reading.md` |
| Live \(C_w\), whole-plan replay and K3-priced Eq. 8 | \(C_w\) 0.681 and replay 0.715 Spearman, both unresolved vs 0.638. K3 repricing gained +0.045 [0.005, 0.109] on one draw and −0.005 [−0.021, 0.006] on the other. Accuracy of new plans chosen by these tests is unknown. | `experiments/E-0154/results/probes/p1.md`, `experiments/E-0155/results/probes/p2.md`, `process/readings/E-0144-p2/reading.md` |
| Kept-response \(C_h\), frozen HX1017 exchange | On six untouched traces, L17/H16 3→2 and H27 2→3 improved its own price by +0.0027, lower bound +0.0007, and reversed Eq. 8. The sign against live \(C_w\) was unresolved. Fork MSE agreed with \(C_h\) in point sign. Whole-plan replay gain was −31×10⁻⁶ [−70, +7]×10⁻⁶. Untouched exchange ranks vs Eq. 8 were −0.09 [−0.12, −0.04]. The registered K4 test retired. | `experiments/E-0165/report.md` |
| First-power width price | Changed 144 DB7 heads at equal bytes, raised native cost 30% and lowered its own cost 24.7%. Head 22/16 stayed at 2 bits. E-0166’s own-rounding measurement favored the squared law, especially above 4 bits. Accuracy unknown. | `experiments/E-0166/report.md`, `experiments/E-0167/report.md` |
| Screened-drift DP | Changed 36 DB7 heads, moved 22/16 to width 4 and reduced summed positive drift from 4.61 to 1.80. Eq. 8 cost rose 3.1×. Accuracy unknown. | `experiments/E-0157/report.md` |

**Open results.** The large \(C_w\) misorders remain unexplained. The earlier approximately 7.6-bit MATH gain of +5.8 ± 2.1 pp had a JSD difference of +1.0 ± 2.8 in the report’s units. The FP32 stop-mass step was deferred, and the cause of the shadow-scale oracle’s worse direction error and JSD remains unknown. `experiments/E-0154/results/probes/p2.md`, `experiments/E-0136/report.md`, `experiments/E-0153/results/probes/p5.md`, `experiments/E-0158/report.md`.

## 7. Papers

1. **GGA+PW-S8.** Chooses state widths with two global DP passes and FP16 pivots. Eq. 8 sums squared write-back gradient-weighted quantization residuals along a reference trajectory. PW keeps the eight most recent pure writes in a separate queue. On Qwen3.5-4B, seven-task macro accuracy was **69.83% vs 63.67%** for STEP+PW-S8 at 5.784 vs 5.790 resident bits/value. On 9B it was **78.63% vs 70.02%**. Calibration was 32 WikiText-2 segments of 2,048 tokens. Evaluation enabled thinking and used a 100,000-token output cap. The allocation objective omits cross-write terms. `process/frontier.md`. [GGA+PW paper](https://arxiv.org/html/2610.39931v1)
2. **PACE-4/8.** Promotes one quarter of the heads in each layer to 8 bits by retained rounding-error energy, approximately \(e_h/(1-a_h^{2d_P})\), and rounds every eight decode steps in the reported setting. The 6.44-bit INT8-buffer row scored **62.6% vs 58.2%** for DAMP INT4 on 4B MATH-500, and **98.7% vs 93.3%** on 9B RULER-32K. Math used greedy decoding, thinking disabled and a 1,024-token cap. The retained-error criterion uses decay and local rounding energy. `process/frontier.md`. [PACE paper](https://arxiv.org/html/2610.29545v1)
3. **Corrected Fisher.** Chooses how many recurrent-state channels to keep per head by minimizing Fisher-weighted truncation loss, with a head-specific correction derived from memory length and calibration window. On GDN-1.3B at 30% kept, 2K calibration gave **38.88 vs 33.80** average retrieval accuracy for plain 2K Fisher. Plain 32K Fisher scored **38.86**. The local Eq. 8 adaptation lost **8.75 ± 2.04 pp** to DB7 at 4.45 bits. `process/frontier.md`, `experiments/E-0138/report.md`. [Corrected Fisher paper](https://arxiv.org/html/2612.12939v1)

## 8. Frozen before invention

| Field | Recorded value and basis |
|---|---|
| Smallest useful gain | **+4 pp MATH** for remedy a minus remedy b is the four-arm design target. E-0162 projects 0.812 power at 930 × 2 under its high-variance proxy. **+3 pp over HX1017** belongs to the separate seven-arm design. The older ordering archive locked **Spearman ≥0.91** for confirmation and **≤0.64** for refutation based on its detectable gain. A separate numerical threshold for prospective pairwise error or retrieval is unknown. `goal.md`, `experiments/E-0162/results/probes/p1.md`, `experiments/E-0153/results/p4_rule.json`. |
| Development units | **930 MATH items × 2 seeds and 546 ZebraLogic puzzles × 2 seeds**, from E-0162 set A after freshness checks, plus retrieval. Set A MATH has 1,078 length-screen-only and 26 length-ledger-only items, drawn from the A0-stopped strata. Set A Zebra has 506 untouched and 40 length-screen-only puzzles. It includes forty grids with both dimensions 4–6. Measured room above DB7 exists on the 3×5, 3×6, 5×3 and 6×3 mix. Exact selected item IDs, seed IDs and retrieval manifest are unknown. `goal.md`, `experiments/E-0162/report.md`, `experiments/E-0162/results/probes/p1.md`. |
| Unread confirmation units | **Unknown.** The MATH set-A count leaves 174 above the planned 930, without a recorded confirmation lock. Set B adds 210 verdict-scored items. A different 210 E-0132 p26 items have ambiguous selection history and appear only in B+. Another 2,801 pool items were never length-screened. ZebraLogic uses all of A, and the other 454 puzzles were previously scored. `experiments/E-0162/report.md`, `experiments/E-0162/results/probes/p1.md`. |
| Trial budget | **64 GPU-h cap, 6,998,368 B state ledger per arm** for G7 and DB7. The four-arm MATH estimate is 9.9 GPU-h. Linear scaling of the recorded Zebra unit cost to 546 × 2 × 4 gives about 15.0 GPU-h. RULER-hard adds an extrapolated 0.55 GPU-h. The total is about **25.4 GPU-h** before qualification or additional work, with actual packed cost unknown. With RC=0 at batch 512, E-0163 measured 4,562 tok/s for DB7 and 5,238 for G7, below the 6,000 requirement. `directives.md`, `experiments/E-0159/report.md`, `experiments/E-0162/results/probes/p1.md`, `experiments/E-0163/report.md`. |
| Paired SE | MATH 930 × 2 projects **1.22 pp** for a−b, **1.08 pp** for a−DB7 and **1.10 pp** for a−G7, from simultaneous half-widths 2.92/2.58/2.64 pp divided by 2.394. For Zebra 546 × 2, the recorded high variance components project **1.68 pp** for a−b. Those components came from 15–18-cell puzzles. Actual Zebra and retrieval SEs are unknown. `experiments/E-0162/results/probes/p1.md`. |

```evidence
deficit: "DB7 vs W4/K3 FP32 state at 4.45 bits/value: MATH 44.58% vs 75.21%, −30.62 ± 3.26 pp; ZebraLogic 22.92% vs 90.00%, −67.08 ± 3.08 pp, process/readings/E-0156-p3/reading.md. Historical G7k3 vs F3 MATH 23.02% vs 77.50%, −54.48 ± 3.13 pp, experiments/E-0153/results/p2_pairs_oriented.csv"
equal_budget_gain: "Archived K3 MATH DB7 over G7 +23.75 ± 2.69 pp; HX1017 over DB7 +9.17 ± 2.17 pp with 512 B slack; experiments/E-0153/results/p2_pairs_oriented.csv and experiments/E-0159/report.md. Faithful packed verdict unknown"
margin: "+4 pp MATH a−b design target, 0.812 projected power. Archive Spearman ≥0.91 confirms and ≤0.64 refutes. Prospective ordering and retrieval margins unknown"
units: "E-0162 set A, 930 MATH items × 2 seeds and 546 ZebraLogic puzzles × 2 seeds, plus retrieval. G7, DB7 and two remedies. MATH drawn from A0-stopped strata. ZebraLogic set A includes forty grids with both dimensions 4–6"
reserved: "Unknown. No unread confirmation manifest is established by the records"
budget: "64 GPU-h experiment cap; 6,998,368 B state ledger for G7 and DB7. About 25.4 GPU-h projected for four-arm MATH, ZebraLogic and RULER-hard. MATH paired SE 1.08–1.22 pp projected, Zebra a−b 1.68 pp under the recorded proxy"
ceiling: "None known that excludes a useful accuracy gain. Archive ordering reference 0.956 with a 60/60 item split and 0.989 by noiseless extrapolation; the 45 non-Eq. 8-built pairs had 0.77 detection probability even for a perfect simulated score, experiments/E-0153/results/probes/p4.md"
```