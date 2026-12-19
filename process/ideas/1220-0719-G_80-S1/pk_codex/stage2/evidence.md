# Evidence sheet — G-80, 1220-0719 S1

Repository paths are relative to `/login2-data/leesangjun/SJ/actquant/rloop` unless shown in full. Scores are MATH / ZebraLogic in that order. Accuracy is in percent and differences are in percentage points (pp).

## 1. Goal

- G-80: “단기적으로는 state 및 KV mixed precision 이 각각에서 기존 최신 최선 연구보다 좋은 모델링을 얻는 거임”
- G-81: “그 단기적인 목표로 state mixed precision 모델링이 기존 최신 최선 연구보다 더 좋게 나오는 거고”
- G-89: “그니까 정답률 자체를 쓰면 벤치마크에 너무 종속적이 잖아”
- G-94: “왜 모델링안하냐고”
- G-97: “같은 비트에서 오차가 덜 쌓이도록 저장 방식 자체를 고치는 것 해도되는데 하드웨어 친화적이어야 됨”
- G-99: “RULER 를 왜재는거지 긴 입력태스크라서? 긴입력은 성능 차이 없는거 알잖아. 긴입력 태스크는 잠시 미루고 긴출력에 집중”
- G-104: “다양한 라운딩 계산 아이디어도 더 시도해봐 프로세스를 밟아도 되고, 왜 디더 같은게 기존 weight kv 등 보다 state quant 에서 중요한지 이유가 있나?”  
  [User’s words](/login2-data/leesangjun/SJ/actquant/rloop/process/goal_sources.md)

S1 tests a benchmark-free per-head state-width model first. The verdict is paired free-generation accuracy on each task at a 16,384-token cap, with two common seeds and capped outputs scored zero. Qwen3.5-4B uses asymmetric AWQ W4, fixed K3 g128, nearest PW-S8, the real 128-token cache path and a bf16 teacher. The nominal state cap is 4.45 bits/value, or 6,998,368 ledger bytes. Long-input evaluation is deferred. Generation keeps its full allowance. Accuracy is reserved for verdicts and labelled diagnosis. [S1 plan](/login2-data/leesangjun/SJ/actquant/rloop/process/plans/1220-0719-G_80/plan.md) · [E-0169 lock and ledger](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0169/results/probes/p4.md)

S1 calls for up to two distinct remedies, frozen nonbenchmark calibration, picks and rankings, forecasts checked on held-out exchanges, and comparisons against G7, DB7, HX1017 and empty-history selection. Its advancement rule requires better ordering than Eq. 8 and empty-history selection and positive simultaneous accuracy lower bounds against every control on both tasks. Deployment requires equal measured packed peak, full codec-oracle agreement and at least 6,000 generated tok/s per RTX PRO 6000. S1 has a 64 GPU-h cap including E-0172. D-151 excludes stride-1 costs, 2-bit-base costs, state head groups and eviction/cap methods. The directives copy still lists 1,500 GPU-h for the broader program. The 12-11 user record removes the program-wide cap, and the S1 plan specifies 64 GPU-h for this trial. [S1 plan](/login2-data/leesangjun/SJ/actquant/rloop/process/plans/1220-0719-G_80/plan.md) · [Directives](/login2-data/leesangjun/SJ/actquant/rloop/process/ideas/1220-0719-G_80-S1/pk_check/directives.md) · [Budget instruction](/login2-data/leesangjun/SJ/actquant/rloop/process/goal_sources.md:65)

## 2. Strongest existing methods

| Allocation | E-0169 MATH | E-0169 ZebraLogic |
|---|---:|---:|
| G7, the published GGA+PW rule adapted to this budget | 26.99 | 19.78 |
| DB7, the registered Eq. 8 DP incumbent | 52.15 | 68.41 |
| SHAM | 54.78 | 68.41 |
| RS | 53.55 | 69.32 |
| HX1017, the strongest observed allocation | 66.24 | 78.21 |

All five ran on the common reference-codec path with 930 MATH and 546 ZebraLogic items, two seeds per item. DB7 beat G7 by **25.16 ± 1.27 / 48.63 ± 1.79 pp**. HX1017 beat DB7 by **14.09 ± 1.13 / 9.80 ± 1.37 pp**. These are paired item-clustered SEs. Standalone arm SEs are unknown. The E-0168 reference-path checks reported zero unexplained discrepancies in the DB7/G7 classified checks. Measured throughput was 3,996 / 4,679 tok/s for DB7 / G7. HX1017’s deployment qualification is unknown. [E-0169 verdict](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0169/results/probes/p5.md) · [E-0168 path and timing](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0168/results/probes/p2.md)

E-0156’s nearby-budget comparisons used a separate panel. At 5.79 bits/value, DB7’s Eq. 8 method scored 73.96 / 88.75. STEP+PW trailed by 12.50 ± 2.34 / 19.58 ± 2.48 pp, and GGA+PW trailed by 1.46 ± 2.08 / 3.54 ± 1.55 pp. At 6.44 bits/value, PACE-4/8 trailed the Eq. 8 DP by 10.00 ± 1.88 / 7.29 ± 2.05 pp. The repaired STEP codec matched the repository CUDA codec in the reported prompt-end check. The local 6.44-bit PACE path used fp16 scales, while the paper harness used fp32 scales. A faithful paper-harness PACE result on the S1 panel is unknown. [E-0156 results](/login2-data/leesangjun/SJ/actquant/rloop/process/readings/E-0156-p3/reading.md) · [Implementation checks](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0160/results/probes/p1.md)

## 3. Deficit, equal-budget gains and oracles

| Task | DB7 | HX1017 | DB7 − HX1017, paired SE | Simultaneous 95% interval |
|---|---:|---:|---:|---:|
| MATH | 52.15 | 66.24 | −14.09 ± 1.13 pp | [−16.99, −11.18] |
| ZebraLogic | 68.41 | 78.21 | −9.80 ± 1.37 pp | [−13.32, −6.28] |

HX1017 cost **5.3846** under Eq. 8 versus **1.8681** for DB7, about **2.88×**. Its ledger was 6,997,856 B, 512 B below DB7. Both used the same codec and K3 setting under a common cap. Exact measured packed-peak equality is unknown. The empty-history selector chose HX1017 as a control on nonbenchmark prompts. HX1017’s lineage includes older accuracy-based selection, which is excluded from S1 cost fitting and calibration. The selection lead over runner-up `d` was 0.586 pp of missing exits, with paired SE unknown. [E-0169 verdict](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0169/results/probes/p5.md) · [Selector and ledger](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0169/results/probes/p4.md) · [HX1017 lineage](/login2-data/leesangjun/SJ/actquant/rloop/process/readings/E-0165-p2/reading.md)

**Gains at the common state cap.** HX1017’s allocation gain is the paired result above. At fixed DB7 widths and identical state arrays, quad dither gained **+16.29 ± 1.15 / +2.29 ± 1.61 pp**, with per-contrast 95% intervals [14.03, 18.49] / [−0.82, 5.50]. IID dither gained **+11.88 ± 1.13 / −3.75 ± 1.51 pp**. Quad exceeded HX1017 by 2.20 pp on MATH and trailed it by 7.51 pp on ZebraLogic, with paired SE unknown. Including all reported bookkeeping puts quad 32 bits over the planner cap. Exact equal-budget codec gain including bookkeeping is unknown. [E-0170 verdict and audit](/login2-data/leesangjun/SJ/actquant/rloop/process/readings/E-0170-fin/reading.md)

**Hindsight gains.** Choosing the best of the three conditional-selector ties gives HX1017’s +14.09 / +9.80 pp over the Eq. 8 tie-break. Making every capped DB7 row correct while keeping finished outcomes fixed would give +46.45 / +29.85 pp. The same oracle on quad gives +28.71 / +17.49 pp. Correcting only quad’s finished errors would give +2.85 / +11.81 pp. A mechanism-specific oracle is unknown. No known ceiling excludes a useful S1 gain. [E-0169 oracle accounting](/login2-data/leesangjun/SJ/actquant/rloop/process/readings/E-0169-p5/reading.md) · [E-0170 oracle accounting](/login2-data/leesangjun/SJ/actquant/rloop/process/readings/E-0170-fin/reading.md)

## 4. Raw paired cases

The stored excerpt procedure uses MATH seed base 162001 and takes the first two IDs in each discordant direction per arm pair. Keeping all rows labelled **A1c right, A1 wrong** yields the two cases below. A1c is HX1017 and A1 is DB7. The full paired row file is recorded on gs15 at `/SSD/actquant_rloop/E-0169/p4/p5out/rows169.jsonl` and was unavailable in the repository. Ten further cases by the same rule, ZebraLogic excerpts, exact first-divergence positions and token-level signals are unknown. [Paired excerpts](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0169/results/p5/pairs12_169.txt) · [Prompt manifest](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0169/results/lock/MATH_MANIFEST169.json) · [Full-row location](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0169/results/probes/p5.md)

| ID | Input | DB7 excerpt and signal | HX1017 excerpt and signal |
|---|---|---|---|
| `mathtrain\|algebra\|1026` | Find the ground-hit time for \(y=-4.9t^2+3.5t+5\), as a common fraction. | “So \(10/7\) is the correct answer.” Continues through “One more check on the arithmetic”. Capped, 33,230 characters. | Ends with boxed \(10/7\). Finished correct, 16,557 characters. |
| `mathtrain\|algebra\|1083` | Find the ground-hit time for \(y=-6t^2-10t+56\), to the nearest hundredth. | Reaches \(2.33\) and continues with “Wait, is the rounding requested for the time or for the result?” Capped, 35,730 characters. | Ends with boxed \(2.33\). Finished correct, 25,950 characters. |

The same file records the reverse direction on `mathtrain|algebra|1003` and `mathtrain|algebra|1037`. DB7 finished correctly in 6,532 and 20,144 characters, respectively. HX1017 capped at 42,197 and 40,067 characters. All 12 stored E-0169 discordant pairs had a capped loser, and some IDs recur across arm pairs. [Full path to paired excerpts](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0169/results/p5/pairs12_169.txt)

## 5. Where the loss sits

**Task and completion.** DB7 / HX1017 cap shares were 46.45 / 31.67% on MATH and 29.85 / 20.15% on ZebraLogic. The HX1017 accuracy gains break down as **14.78 pp fewer caps offset by 0.69 pp more wrong finishes** on MATH, and **9.71 pp fewer caps plus 0.09 pp fewer wrong finishes** on ZebraLogic. Among finished answers, DB7 / HX1017 scored 97.39 / 96.93% and 97.52 / 97.94%. G7’s cap shares were 72.20 / 75.37% and its finished-answer accuracy was 97.10 / 80.30%. E-0168’s historical RULER-hard scores were 91.17–91.33% across five arms. E-0169 and E-0170 did not measure RULER-hard. [Cap table](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0169/results/p5/cap_table.md) · [Outcome accounting](/login2-data/leesangjun/SJ/actquant/rloop/process/readings/E-0169-p5/reading.md) · [E-0168 RULER record](/login2-data/leesangjun/SJ/actquant/rloop/process/readings/E-0168-p4/reading.md)

**MATH length, using the A0 bins.** Percentages below are DB7 → HX1017. Per-bin paired SEs are unknown. [Stratified analysis](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0169/results/p5/analysis169.json:399)

| A0 tokens | Items | Accuracy | Cap share |
|---|---:|---:|---:|
| 2–4K | 118 | 80.5 → 91.9 | 19.5 → 7.6 |
| 4–8K | 581 | 56.9 → 71.9 | 41.3 → 25.4 |
| 8–12K | 184 | 29.1 → 43.2 | 69.6 → 54.9 |
| 12–16K | 47 | 12.8 → 21.3 | 87.2 → 78.7 |

**ZebraLogic grid.** Percentages are DB7 → HX1017. Per-grid paired SEs are unknown. [Stratified analysis](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0169/results/p5/analysis169.json:875)

| Grid | Items | Accuracy | Cap share |
|---|---:|---:|---:|
| 2×2 | 40 | 100 → 98.75 | 0 → 1.25 |
| 2×3 | 40 | 97.5 → 95 | 2.5 → 5 |
| 2×4 | 40 | 97.5 → 95 | 2.5 → 3.75 |
| 2×5 | 40 | 92.5 → 95 | 5 → 2.5 |
| 2×6 | 40 | 87.5 → 92.5 | 8.75 → 5 |
| 3×2 | 40 | 96.25 → 97.5 | 2.5 → 1.25 |
| 3×3 | 40 | 82.5 → 93.75 | 17.5 → 3.75 |
| 3×4 | 40 | 63.75 → 82.5 | 32.5 → 16.25 |
| 3×5 | 7 | 42.86 → 71.43 | 50 → 21.43 |
| 3×6 | 5 | 30 → 50 | 70 → 50 |
| 4×2 | 40 | 81.25 → 93.75 | 13.75 → 6.25 |
| 4×3 | 40 | 56.25 → 73.75 | 38.75 → 22.5 |
| 4×5 | 1 | 50 → 100 | 50 → 0 |
| 5×2 | 40 | 46.25 → 73.75 | 52.5 → 25 |
| 5×3 | 8 | 18.75 → 37.5 | 81.25 → 56.25 |
| 6×2 | 40 | 16.25 → 46.25 | 83.75 → 50 |
| 6×3 | 6 | 0 → 8.33 | 100 → 91.67 |
| 4×6, 5×5, 5×6, 6×4, 6×5, 6×6 | 39 total | 0 → 0 in every cell | 100 → 100 in every cell |

- **Selector and ordering.** Empty-history missing exits were 91.309% for DB7 and 88.086% for HX1017. Under midpoint conditioning, DB7, RS and HX1017 all had 869/1,024 missing exits. Paired SEs against DB7 were 0.60 pp for RS and 0.79 pp for HX1017. Across 15 role pairs, Eq. 8 / A.md / prior-only ordering errors were 63.3 / 30.0 / 23.3% on MATH and 50.0 / 43.3 / 36.7% on ZebraLogic. On resolved pairs, A.md tied the prior-only order on both tasks. [Selector and ordering results](/login2-data/leesangjun/SJ/actquant/rloop/process/readings/E-0169-p5/reading.md)
- **State and KV.** Forced-text log-norm slopes at layer 22 head 16 were +1.655 for DB7 and +1.601 for HX1017 per 1,000 tokens, both at 2 bits, with paired SE unknown. Across plans, head-slope correlations were 0.978–0.993. In an earlier replay, K3-on/off plan scores correlated at Spearman 0.997 for replay distance and 0.992 for ΔNLL. K3 versus clean Eq. 8 pricing changed accuracy-order Spearman by +0.045 in one calibration draw and −0.005 in the other. The paired DB7–HX1017 verdict used one KV setting, one cap and one model. Its breakdown across these factors is unknown. [State drift](/login2-data/leesangjun/SJ/actquant/rloop/process/readings/E-0157-p1/reading.md) · [K3 replay](/login2-data/leesangjun/SJ/actquant/rloop/process/readings/E-0155-p2/reading.md) · [KV pricing](/login2-data/leesangjun/SJ/actquant/rloop/process/readings/E-0144-p2/reading.md)
- **Codec.** Quad reduced caps by 17.74 / 12.36 pp and added 1.45 / 10.07 pp of wrong finishes. Finished-answer accuracy for DB7 / quad / iid was 97.39 / 96.00 / 96.13% on MATH and 97.52 / 85.68 / 81.90% on ZebraLogic. In live-path forced replay of 491 two-bit heads, quad raised state error by 0.7% on ZebraLogic and 5% on DeepScaleR at write 63, then reduced it by 23.8 / 29.2% and 21.6 / 30.1% at writes 255 / 511, respectively. [Codec replay and verdict](/login2-data/leesangjun/SJ/actquant/rloop/process/readings/E-0170-fin/reading.md)
- **Earlier cap-text panel.** Across 156 selected 7 MB MATH pairs, the excess of capped rows containing a detected correct conclusion accounted for 48.2% of the cap gap [32.3, 61.6]. Requiring a scorer-accepted boxed answer gave 7.2% [3.9, 10.7]. This panel used different plan pairs from the S1 deficit. [E-0153 cap-text analysis](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0153/results/probes/p5.md)

## 6. Failed attempts and unresolved results

| Attempt | Recorded outcome |
|---|---|
| E-0168 growth screen | A1 scored 51.29 / 65.48, versus DB7 at 53.23 / 66.85. A1 lost to the promotion sham by 4.46 ± 1.02 / 2.29 ± 1.25 pp. [E-0168 results](/login2-data/leesangjun/SJ/actquant/rloop/process/readings/E-0168-p4/reading.md) |
| E-0168 whole-plan replay selection | B1 scored 54.62 / 68.59, gaining +1.40 ± 1.01 / +1.74 ± 1.19 pp over DB7. Its simultaneous MATH upper bound was +3.984 pp, just below the prior +4 pp criterion. Replay and Eq. 8 tied on resolved ordering errors. [E-0168 results](/login2-data/leesangjun/SJ/actquant/rloop/process/readings/E-0168-p4/reading.md) |
| E-0169 conditional exit selector | The tie-break picked DB7. A1−DB7 was zero on both tasks. A1−SHAM was −2.63 ± 1.07 / 0.00 ± 1.28 pp. A1 failed advancement. Its forecast had the control at 54.2 / 67.4 versus observed 66.24 / 78.21. [Lock](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0169/results/probes/p4.md) · [Verdict](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0169/results/probes/p5.md) |
| E-0169 rank-one carry | Lost evicted-write energy fell 44.6%, short of the frozen 50% gate. Generated-answer score unknown. [Gate result](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0169/results/probes/p1.md) |
| E-0165 retained-response price | On the frozen HX1017 exchange, its own cost improved by +2.69×10⁻³. Whole-plan teacher-distance gain was −31×10⁻⁶ [−70, +7]×10⁻⁶. [E-0165 results](/login2-data/leesangjun/SJ/actquant/rloop/process/readings/E-0165-p2/reading.md) |
| Live readout and whole-plan replay scores | Live \(C_w\) gave Spearman 0.681 against Eq. 8 at 0.638, paired difference +0.043 [−0.070, +0.126]. K3 replay distance gave 0.715, paired difference +0.077 [−0.146, +0.357]. [Live readout](/login2-data/leesangjun/SJ/actquant/rloop/process/readings/E-0154-p1/reading.md) · [Whole-plan replay](/login2-data/leesangjun/SJ/actquant/rloop/process/readings/E-0155-p2/reading.md) |
| E-0167 first-power width price | Changed 144/768 heads at the S1 cap. Generated-answer score unknown. [E-0167 results](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0167/results/probes/p1.md) |
| E-0170 computed rounding | Fixed-in-time and Weyl dither diverged in the forced-trace screen. IID lost 3.75 ± 1.51 pp on ZebraLogic. Quad/iid had 116,608 / 118,016 unequal full-oracle values. Nearest/quad/iid ran at 3,648 / 2,768 / 3,553 tok/s in single windows with different workloads. The 768-bit difference between the planner cap and measured arrays remains unreconciled. [Forced-trace screen](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0170/results/lock/RESULT.md) · [Final audit](/login2-data/leesangjun/SJ/actquant/rloop/process/readings/E-0170-fin/reading.md) |

The cause of HX1017’s advantage despite its higher Eq. 8 cost remains unknown. The record also leaves open the cause of the midpoint-selector reversal and which paired transitions produced quad’s extra ZebraLogic wrong finishes. [E-0169 reading](/login2-data/leesangjun/SJ/actquant/rloop/process/readings/E-0169-p5/reading.md) · [E-0170 reading](/login2-data/leesangjun/SJ/actquant/rloop/process/readings/E-0170-fin/reading.md)

## 7. Papers

1. **GGA + PW-S8.** A global DP chooses per-head widths and FP16 pivots using Eq. 8, which sums squared gradient-weighted candidate writeback residuals along a reference trajectory. PW-S8 buffers recent writes as FP8 vector pairs. On Qwen3.5-4B, GGA+PW scored **69.83% vs 63.67%** for STEP+PW across seven tasks, at 5.784 vs 5.790 resident bits/value. The 9B scores were **78.63% vs 70.02%**. The paper used a 100,000-token output allowance and a repetition stop rule. [Ranked frontier](/login2-data/leesangjun/SJ/actquant/rloop/process/frontier.md:20) · [GGA paper, evaluation and Table 7](https://arxiv.org/html/2610.39931v1)
2. **PACE-4/8.** Gives 8 bits to the quarter of heads in each layer with the largest estimated retained rounding error, approximately \(e_h/(1-a_h^{2dP})\). It buffers writes and rounds every \(dP\) decode steps. On Qwen3.5-4B at 6.44 bits/value, PACE with an INT8 buffer scored **62.6% vs 58.2%** for DAMP INT4 on MATH-500, and **80.8% vs 79.9%** across five tasks. Math decoding was greedy and capped at 1,024 tokens. The paper’s separate 6.82-bit PACE-4/8 row averages 79.1%. [Ranked frontier](/login2-data/leesangjun/SJ/actquant/rloop/process/frontier.md:21) · [PACE paper, §§3, 6 and Table 1](https://arxiv.org/html/2610.29545v1)
3. **LeapQuant, recent codec alternative.** Quantizes once per window and uses a small set of high-precision compensator tokens to absorb large state components before smoothing and quantizing the residual. Its design targets repeated rounding and residual outliers. At 4 bits, Table 1 reports **78.3% vs 45.0%** for TurboQuant and **84.0%** for FP32, averaged over 12 model–task pairs spanning Qwen3.5-9B, GLM-5.3-Flash and Qwen3.8-Flash-Next. S1-setting accuracy and resident bytes are unknown. [Ranked frontier](/login2-data/leesangjun/SJ/actquant/rloop/process/frontier.md:25) · [LeapQuant paper, §4 and Table 1](https://arxiv.org/html/2609.38166v3)

## 8. Frozen before invention

| Field | Record and reason |
|---|---|
| Smallest useful gain | **Numeric S1 margin unknown.** S1 freezes positive simultaneous lower bounds on both tasks against every control, jointly with better ordering. The prior width trials used +4 pp over sham, and E-0170 used +2.5 pp with a two-task codec criterion. Those thresholds belong to their respective trials. [S1 rule](/login2-data/leesangjun/SJ/actquant/rloop/process/plans/1220-0719-G_80/plan.md:15) · [Prior width criterion](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0169/results/probes/p5.md) · [Codec criterion](/login2-data/leesangjun/SJ/actquant/rloop/process/readings/E-0170-fin/reading.md) |
| Development units | E-0172 targeted 930 MATH and 546 ZebraLogic items. Its recorded `all_fresh=true` audit covers **441 MATH**, **546 ZebraLogic** and **512 DeepScaleR calibration prompts**. The MATH bins are **118 / 109 / 167 / 47**, with shortfalls of **472** in 4–8K and **17** in 8–12K. The audit records zero overlap with E-0169 for these manifests. The locked empty-history rule uses 16 plans and common calibration seed bases 172001/172002. The preflight produced 16/16 exit flags on one calibration prompt. The full selector pick, ranking and paired SE are unknown. [E-0172 brief](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0172/calls/exec_p1.PROMPT.md) · [Freshness audit](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0172/results/lock/lock/freshness172.json) · [MATH bin audit](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0172/results/lock/lock/mathman172_info.json) · [Selector lock](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0172/results/lock/lock/rule172.json) · [Job record](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0172/jobs.jsonl) |
| Unread confirmation units | **Unknown.** The S1 plan calls for confirmation after a successful development verdict. E-0172 supplies development inputs and E-0170 reused E-0169’s verdict items. [S1 plan](/login2-data/leesangjun/SJ/actquant/rloop/process/plans/1220-0719-G_80/plan.md:15) · [Manifest reuse](/login2-data/leesangjun/SJ/actquant/rloop/process/readings/E-0170-fin/reading.md) |
| Budget and precision | **≤64 GPU-h for S1 including E-0172**, with a **30 GPU-h** E-0172 input-stage allowance. E-0169’s five-plan scoring projection was **13.3 GPU-h** for 930 + 546 items, two seeds. On that historical panel the DB7–HX1017 paired SE was **1.13 / 1.37 pp**, with simultaneous critical value **2.576**, giving half-widths of about **2.91 / 3.53 pp**. E-0172’s attainable SE is **unknown**. Scaling only by item count under unchanged item-level paired variance gives an illustrative **1.64 / 1.37 pp**, or half-widths **4.22 / 3.53 pp** at the same critical value. The audited MATH length mix differs. [S1 cap](/login2-data/leesangjun/SJ/actquant/rloop/process/plans/1220-0719-G_80/plan.md:15) · [E-0172 allowance](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0172/calls/exec_p1.PROMPT.md:10) · [E-0169 projection](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0169/results/probes/p4.md:39) · [Historical SEs](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0169/results/probes/p5.md) |

```evidence
deficit: "DB7 52.15 / 68.41 vs HX1017 66.24 / 78.21 (MATH / ZebraLogic %), −14.09 ± 1.13 / −9.80 ± 1.37 pp paired SE, experiments/E-0169/results/probes/p5.md"
equal_budget_gain: "Common state cap, fixed K3 and codec: HX1017 +14.09 / +9.80 pp, 512 fewer ledger bytes, experiments/E-0169/results/probes/p4.md and p5.md. Exact matched packed-peak gain unknown. Quad +16.29 / +2.29 pp with identical state arrays, 32 bits over planner cap including bookkeeping, process/readings/E-0170-fin/reading.md."
margin: "Numeric S1 margin unknown. Frozen S1 rule requires positive simultaneous lower bounds against every control on both tasks and better ordering than Eq. 8 and empty-history selection, process/plans/1220-0719-G_80/plan.md."
units: "E-0172 audited 441 MATH and 546 ZebraLogic development items, with 512 disjoint DeepScaleR calibration prompts and 16 locked selector plans. MATH target 930, shortfall 489. experiments/E-0172/results/lock/lock/freshness172.json and mathman172_info.json."
reserved: "unknown"
budget: "S1 ≤64 GPU-h including E-0172, which has a 30 GPU-h allowance. State cap 6,998,368 ledger B, nominal 4.45 bits/value. Historical paired SE 1.13 / 1.37 pp at 930 / 546 items × two seeds. Attainable SE on the new panel unknown."
ceiling: "none known"
```