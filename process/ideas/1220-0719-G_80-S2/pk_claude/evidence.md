# G-80 S2 evidence sheet · Recurrent-state rounding

## 1. Goal

- **G-80** “단기적으로는 state 및 KV mixed precision 이 각각에서 기존 최신 최선 연구보다 좋은 모델링을 얻는 거임”
- **G-81** “그 단기적인 목표로 state mixed precision 모델링이 기존 최신 최선 연구보다 더 좋게 나오는 거고”
- **G-97** “같은 비트에서 오차가 덜 쌓이도록 저장 방식 자체를 고치는 것 해도되는데 하드웨어 친화적이어야 됨”
- **G-99** “RULER 를 왜재는거지 긴 입력태스크라서? 긴입력은 성능 차이 없는거 알잖아. 긴입력 태스크는 잠시 미루고 긴출력에 집중”
- **G-104** “다양한 라운딩 계산 아이디어도 더 시도해봐 프로세스를 밟아도 되고, 왜 디더 같은게 기존 weight kv 등 보다 state quant 에서 중요한지 이유가 있나?”

Source `process/goal_sources.md`, lines 115–116, 134, 136 and 141.

**Verdict.** Free-generation MATH and ZebraLogic accuracy at equal measured runtime bytes, with two seeds, a 16,384-token cap and capped answers scored zero. Accuracy is reserved for verdicts and labelled diagnosis. Cost modelling uses benchmark-free signals, with forecasts locked before judging held-out plans. Long-input scoring is deferred. Source `goal_card.md`, `directives.md` D-151 and D-152, and `experiments/E-0170/results/probes/fin.md`.

**S2 conditions.** Qwen3.5-4B with fixed AWQ W4 awqclipstd, K3 KIVI g128, real 128-token cache chunks, per-head state widths and PW-S8. Compare nearest, quad and the selected codecs on the same fresh items at fixed HX1017 widths. Freeze both trials before either reveals answers. The three authors work independently, with Gemini proposing only. Two distinct remedies pass mathematical, clipping, storage and operation-cost checks. Charge counters and seeds, reconcile the 32-bit overrun, check rounding and chunk joins against the reference, and measure matched-workload throughput. The packed deployment bar is 6,000 generated tok/s per RTX PRO 6000. An over-budget reference is diagnostic. D-151 excludes stride-1 cost sampling, all-2-bit-base costs, grouped-head state costs and eviction or a cache cap. Sources `goal.md`, `goal_card.md`, `directives.md` D-151–D-153 and `CHARTER.md` §§1, 3 and 5.

**Budget.** The nominal DB7 state ledger is 6,998,368 B per sequence, about 4.45 bits/value. HX1017’s ledger is 6,997,856 B. The standing per-experiment limit is 64 GPU-h unless approved. The Dec 11 record removes the program-wide 1,500 GPU-h cap, while the Dec 19 D-151 text still lists 1,500 GPU-h. The controlling program-wide limit is `unknown`. Sources `experiments/E-0169/results/probes/p4.md`, `CHARTER.md` §5, `process/goal_sources.md:65` and `directives.md`.

## 2. Strongest existing methods in this setting

Accuracy is in percent. All rows use the same 930 MATH and 546 ZebraLogic items, two seeds per item, fixed K3 and the same generation cap.

| Method | MATH | ZebraLogic | Paired difference vs nearest DB7, pp ± SE |
|---|---:|---:|---|
| Nearest HX1017, selected by empty-history exit rate | 66.24 | **78.21** | +14.09 ± 1.13 / +9.80 ± 1.37 |
| Quad dither on DB7 widths | **68.44** | 70.70 | +16.29 ± 1.15 / +2.29 ± 1.61 |
| Nearest DB7, Eq. 8 dynamic program | 52.15 | 68.41 | Reference |
| Published GGA+PW allocation rule, G7 | 26.99 | 19.78 | −25.16 ± 1.27 / −48.63 ± 1.79 |

Sources `process/readings/E-0169-p5/reading.md` and `experiments/E-0170/results/fin/analysis170.json`.

**Faithful published comparison.** G7 was scored on the common reference path. E-0156’s STEP+PW and PACE verdicts used a decoded-state research path with recorded implementation differences. E-0164 ran a packed serving smoke for GGA+PW, Eq. 8 DP and STEP+PW at 5.79 bits/value and recorded no accuracy verdict. Faithful packed STEP+PW and PACE accuracy at the S2 setting is `unknown`. Sources `process/readings/E-0156-p3/reading.md`, `process/readings/E-0160-p1/reading.md` and `experiments/E-0164/results/probes/p1.md`.

## 3. Deficit, equal-budget gains and hindsight gains

**Fixed-width rounding comparison.** Quad minus nearest DB7 is **+16.29 ± 1.15 pp MATH** (95% CI [14.03, 18.49]) and **+2.29 ± 1.61 pp ZebraLogic** ([−0.82, 5.50]). On ZebraLogic, quad cuts cap hits by **12.36 pp** and increases finished wrong answers by **10.07 pp**. The paired SE of the finished-wrong change is `unknown`. Quad on DB7 trails nearest HX1017 by **7.51 pp** on ZebraLogic and leads by **2.20 pp** on MATH. That contrast changes widths and rounding together, and its paired SE is `unknown`. Quad versus nearest at fixed HX1017 widths is `unknown`. Sources `experiments/E-0170/results/fin/analysis170.json`, `process/readings/E-0170-fin/reading.md` and `goal.md`.

**Reference precision.** Nearest DB7 uses the same quantized weights, KV and state widths as quad. The original bf16 model with unmodified state and KV has a score of `unknown` on these manifests. On E-0156’s separate manifests, its **W4/K3 fp32-state** arm scored **75.21 / 90.00%**. Its lead over the 4.45-bit reference was **30.62 ± 3.26 / 67.08 ± 3.08 pp**. FP32 state storage is outside the S2 codec budget. Sources `process/readings/E-0170-fin/reading.md` and `process/readings/E-0156-p3/reading.md`.

**Budget accounting.** Quad’s gain over DB7 used identical measured state arrays of **55,986,176 bits per sequence**. The reported **800 bits** of counter and seed bookkeeping bring the total to **55,986,976 bits**, **32 bits above** the **55,986,944-bit** planner cap. The incremental cost relative to the original scheduler and exact packed peak equality are `unknown`. HX1017’s gains over DB7 fit the same nominal ledger cap with 512 B to spare. A gain at verified equal measured runtime bytes is `unknown`. Sources `experiments/E-0170/results/probes/p1.md`, `process/readings/E-0170-fin/reading.md` and `experiments/E-0169/results/probes/p4.md`.

**Hindsight accounting.** Retaining quad and restoring every answer nearest DB7 got right where quad failed adds **63/1,860 = 3.39 pp MATH** and **121/1,092 = 11.08 pp ZebraLogic** on the stored rows. For quad’s finished errors alone, the corresponding gains are **14/1,860 = 0.75 pp** and **107/1,092 = 9.80 pp**. Perfect correction of all remaining quad caps would add **28.71 / 17.49 pp**. Perfect correction of all quad finished errors would add **2.85 / 11.81 pp**. These gains use verdict hindsight. A ceiling that excludes a useful S2 gain is `none known`. Sources `experiments/E-0170/results/fin/rows170.jsonl.gz` and `process/readings/E-0170-fin/reading.md`.

## 4. Twelve paired ZebraLogic cases

**Rule.** Filter to cells where nearest DB7 is correct and quad finishes wrong. Sort by full item ID lexicographically, then seed label numerically, and take the first 12 of 107. All twelve are 2-house puzzles that request reasoning and a JSON house assignment. Each has recorded `(correct, capped)` of **(1, 0)** for DB7 and **(0, 0)** for quad. The saved paired rows contain these flags and the seed label. The generated output snippets, exact point of divergence, token counts and logits for these cases are `unknown`. The gold assignments below come from the manifest.

| Item ID | Seed label | Input clues, shortened | Gold assignment, house 1 → house 2 |
|---|---:|---|---|
| `zebra\|e169-2x2-1` | 162001 | Eric is right of the German. | Peter, German → Eric, Swede |
| `zebra\|e169-2x2-11` | 162001 | The trade-school graduate and Alice are each outside house 1. | Carol, high school → Alice, trade school |
| `zebra\|e169-2x2-15` | 162001 | Peter is a doctor. Carol is outside house 1. | Peter, doctor → Carol, engineer |
| `zebra\|e169-2x2-17` | 162002 | Fred’s parent is outside house 1. Eric is Fred’s parent. | Arnold, Samantha → Eric, Fred |
| `zebra\|e169-2x2-19` | 162001 | Arnold is in house 2. Eric smokes Blue Master. | Eric, Blue Master → Arnold, Blends |
| `zebra\|e169-2x2-21` | 162001 | Alice is outside house 2. House 1 is Craftsman-style. | Alice, Craftsman → Carol, Victorian |
| `zebra\|e169-2x2-23` | 162002 | Carol is immediately left of the person with a doctorate. | Carol, master → Eric, doctorate |
| `zebra\|e169-2x2-24` | 162002 | Peter loves yellow. Bob is in house 1. | Bob, purple → Peter, yellow |
| `zebra\|e169-2x2-28` | 162002 | The classical listener is outside house 2. Alice loves hip hop. | Arnold, classical → Alice, hip hop |
| `zebra\|e169-2x2-29` | 162001 | Bob is outside house 2. The yellow fan is outside house 1. | Bob, blue → Peter, yellow |
| `zebra\|e169-2x2-30` | 162002 | The fish enthusiast is outside house 1. Peter owns the rabbit. | Peter, rabbit → Alice, fish |
| `zebra\|e169-2x2-33` | 162001 | Arnold and the Huawei P50 user are each outside house 1. | Peter, Samsung Galaxy S21 → Arnold, Huawei P50 |

Full paths for all cases: [paired outcome rows](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0170/results/fin/rows170.jsonl.gz), [input and gold manifest](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0169/results/lock/ZEBRA_MANIFEST169.json). The original score directories recorded on gs15 are `/SSD/actquant_rloop/E-0169/p4/score` and `/SSD/actquant_rloop/E-0170/p3/score`. Sources `experiments/E-0170/results/probes/fin.md` and `experiments/E-0170/results/lock/queue_score170.txt`.

## 5. Where the loss sits

**Paired outcomes.** Counts below join the saved rows by task, item and seed. Rows are nearest DB7 outcomes. Columns are quad outcomes. Paired SEs for the individual transitions are `unknown`. Source `experiments/E-0170/results/fin/rows170.jsonl.gz`.

| Task | Nearest DB7 outcome | Quad capped | Quad finished wrong | Quad correct |
|---|---|---:|---:|---:|
| MATH | Capped | 482 | 20 | 362 |
| MATH | Finished wrong | 3 | 19 | 4 |
| MATH | Correct | 49 | 14 | 907 |
| ZebraLogic | Capped | 177 | 17 | 132 |
| ZebraLogic | Finished wrong | 0 | 5 | 14 |
| ZebraLogic | Correct | 14 | **107** | 626 |

On ZebraLogic, **107 of quad’s 129 finished errors** came from cells DB7 answered correctly. **17** came from DB7-capped cells and **5** from cells both arms finished wrong. The record therefore contains losses among previously correct finishes as well as cap rescues. Source `experiments/E-0170/results/fin/rows170.jsonl.gz`.

**Task and rounding setting.**

| Measure | MATH | ZebraLogic |
|---|---:|---:|
| Cap share, nearest / quad / iid | 46.45 / 28.71 / 33.39% | 29.85 / 17.49 / 21.06% |
| Finished accuracy, nearest / quad / iid | 97.39 / 96.00 / 96.13% | 97.52 / 85.68 / 81.90% |
| Quad minus nearest, finished-wrong share | +1.45 pp | +10.07 pp |
| iid minus nearest, overall accuracy | +11.88 ± 1.13 pp | −3.75 ± 1.51 pp |
| Quad minus iid, overall accuracy | +4.41 ± 0.94 pp | +6.04 ± 1.53 pp |

Sources `experiments/E-0170/results/fin/analysis170.json`, `experiments/E-0170/results/probes/fin.md` and `process/readings/E-0170-fin/reading.md`.

**Length, grid and flat comparisons.** Nearest HX1017 minus nearest DB7 is **+11.4, +15.0, +14.1 and +8.5 pp** in the A0 MATH bins 2–4K, 4–8K, 8–12K and 12–16K respectively, with **118, 581, 184 and 47 items**. On ZebraLogic, HX1017 leads in the reported 3×3, 4×2, 4×3, 5×2 and 6×2 grids and trails 95.0% to 97.5% in the 2×3 and 2×4 grids. Quad accuracy by length or grid is `unknown` in the reported breakdowns. The earlier E-0168 five-arm RULER result spans **91.17–91.33%**. E-0169 and E-0170 deferred that verdict. Sources `experiments/E-0169/results/probes/p5.md`, `process/readings/E-0169-p5/reading.md`, `experiments/E-0168/results/probes/p4.md` and `experiments/E-0170/results/probes/fin.md`.

**State and serving path.** On forced replay over 491 width-2 heads, quad changes squared state error at write 63 by **+0.7% ZebraLogic / +5% DeepScaleR**. At writes 255 and 511 it reduces error by **23.8% / 29.2%** on ZebraLogic and **21.6% / 30.1%** on DeepScaleR. Removing the 20 worst baseline heads leaves **10.2–14.7%** late reductions. At 256 rows, state-kernel medians for nearest / quad / iid are **21.0 / 29.6 / 26.4 ms per step**. Quad adds about **60** integer operations per 2-bit element per token, versus **41** for iid. Single 300-second engine windows give **3,648 / 2,768 / 3,553 tok/s**, with different generated workloads and no timing SE. Sampled dither-stage and chunk-join checks passed exactly. The full kernel reference check counted **116,608 of 118,016** unequal values for the dither modes, concentrated at fit-factor differences. Matched-workload throughput after optimization is `unknown`. Sources `experiments/E-0170/results/probes/p1.md`, `process/readings/E-0170-fin/reading.md` and `experiments/E-0171/calls/exec_p1.PROMPT.md`.

## 6. Failed attempts and unexplained results

| Change | Recorded result | Source |
|---|---|---|
| Fixed subtractive dither and golden-ratio Weyl schedule | Fixed diverged. At write 511, Weyl relative squared state errors were roughly \(2\times10^8\) on ZebraLogic and \(2\times10^{10}\) on DeepScaleR, versus nearest 0.568 and 0.616. Generated accuracy `unknown`. | `scouts/1220-0120-gemini/check/RESULT.md` |
| Rank-1 lost-update carry | Pooled lost evicted-write energy fell 44.6%, below the frozen 50% gate. Thirteen of 24 layers met the gate individually. Two unfused power iterations added 52% to step time. Generated accuracy `unknown`. | `experiments/E-0169/results/probes/p1.md` |
| Conditional reasoning-exit selector | DB7, RS and HX1017 tied at 869/1,024 missing exits. Eq. 8 broke the tie for DB7. Verdict accuracy was 52.15/68.41% for DB7, 53.55/69.32% for RS, 54.78/68.41% for SHAM and 66.24/78.21% for the empty-history pick HX1017. | `process/readings/E-0169-p5/reading.md` |
| Live token-local \(C_w\) and whole-plan replay as width predictors | Spearman 0.681 and 0.715, respectively, versus Eq. 8 at 0.638. \(C_w\)’s paired gain was +0.043, CI [−0.070, +0.126]. The replay forecast was 0.75–0.90. | `experiments/E-0154/results/probes/p1.md`, `process/readings/E-0155-p2/reading.md` |
| Published rivals at other state budgets | At 5.79 bits/value, STEP+PW trailed DP by 12.50 ± 2.34 / 19.58 ± 2.48 pp. At 6.44 bits/value, PACE-4/8 trailed DP by 10.00 ± 1.88 / 7.29 ± 2.05 pp. The verdict path had the implementation limits listed in §2. | `process/readings/E-0156-p3/reading.md` |

Quad’s MATH gain was **+16.29 pp** against a frozen **+1 to +5 pp** forecast. The mechanism behind the **107 ZebraLogic correct-to-finished-wrong transitions**, iid’s ZebraLogic loss and the magnitude of quad’s MATH gain is `unknown`. Sources `process/readings/E-0170-fin/reading.md` and `experiments/E-0170/results/fin/rows170.jsonl.gz`.

## 7. Papers

- **GGA+PW-S8.** A global dynamic program chooses per-head widths under a state budget by minimizing gradient-weighted writeback perturbation cost. PW-S8 keeps recent pure writes in an FP8 window. On Qwen3.5-4B, the seven-task macro score was **69.83% vs 63.67%** for STEP+PW-S8 at **5.784 vs 5.790 resident bits/value**. [GGA paper, Tables 7–8](https://arxiv.org/html/2610.39931v1)
- **PACE.** Periodic state writes buffer recent updates. PACE-4/8 ranks heads for 8-bit promotion by estimated retained rounding error, using the write period and head decay. At **6.44 bits/value** on Qwen3.5-4B, the INT8-buffer variant scored **62.6% vs 58.2%** for DAMP INT4 on MATH-500 and **100.0% in both arms** on RULER-32K. [PACE paper, §5 and Table 1](https://arxiv.org/html/2610.29545v1)
- **Lost in Rounding.** The recent rounding alternative uses conditionally unbiased stochastic rounding for bf16 recurrent-state writeback. Its experiment targets bias in repeated rounding while holding state width fixed. With an integer-hash generator on Qwen3.5-9B at a 32K cap, accuracy was **85.6% vs 70.8%** with nearest rounding, and cap hits were **113 vs 223**. [Lost in Rounding, Table 3](https://arxiv.org/html/2611.12127v1)

## 8. Freeze record

| Field | Recorded value and reason |
|---|---|
| Smallest useful gain | **S2 `unknown`.** The prior E-0170 lock required at least +2.5 pp MATH with a positive paired 95% lower bound and no resolved loss on ZebraLogic or RULER. Its fin brief applied the two long-output tasks after G-99, leaving the original joint flag unresolved. The margin’s rationale is `unknown`. Sources `experiments/E-0170/results/lock/LOCK170.json` and `experiments/E-0170/results/probes/fin.md`. |
| Development units | **930 MATH and 546 ZebraLogic items × seed labels 162001/162002**, already used by E-0169 and E-0170. Actual engine seeds add the item index. These shared cells support paired development comparisons. S2’s fresh trial units are `unknown`. Sources `experiments/E-0169/results/probes/p3.md` and `experiments/E-0170/results/lock/LOCK170.json`. |
| Reserved confirmation | **S2 `unknown`.** The separate S1 E-0172 audit contains **441 MATH and 546 ZebraLogic** items with no recorded overlap with E-0169. The selector brief reserves these from benchmark scoring and uses a separate 512-prompt calibration set. S2 reservation and human access history are `unknown`. Sources `experiments/E-0172/results/lock/freshness172.json` and `experiments/E-0172/calls/exec_p1.PROMPT.md`. |
| Trial budget | **S2 `unknown`.** The 64 GPU-h standing per-experiment cap applies unless approved. E-0170’s p1 request was 3 GPU-h within a 14 GPU-h experiment envelope. The 2.43 of 3 GPU-h A0 screen belongs to E-0169 p3. Sources `CHARTER.md` §5, `experiments/E-0170/calls/exec_p1.PROMPT.md` and `experiments/E-0169/results/probes/p3.md`. |
| Reachable paired SE | **S2 `unknown`.** E-0170 observed 1.15 pp MATH and 1.61 pp ZebraLogic for quad versus nearest DB7, using both seeds clustered by item. Fresh HX1017-width contrasts have no recorded precision forecast. Source `experiments/E-0170/results/fin/analysis170.json`. |

```evidence
deficit: "ZebraLogic quad-DB7 70.70% vs nearest DB7 68.41%, +2.29 ± 1.61 pp accuracy; finished-wrong share +10.07 pp, paired SE unknown. MATH 68.44% vs 52.15%, +16.29 ± 1.15 pp. experiments/E-0170/results/fin/analysis170.json and process/readings/E-0170-fin/reading.md. Quad-DB7 vs nearest HX1017 on ZebraLogic 70.70% vs 78.21%, −7.51 pp, paired SE unknown; widths and rounding both differ."
equal_budget_gain: "Verified equal measured runtime bytes: unknown. Equal state arrays: quad over DB7 +16.29 ± 1.15 pp MATH and +2.29 ± 1.61 pp ZebraLogic; charged bookkeeping puts the reported total 32 bits above the planner cap. At the same nominal ledger cap, nearest HX1017 over nearest DB7 +14.09 ± 1.13 and +9.80 ± 1.37 pp, using 512 fewer ledger bytes. process/readings/E-0170-fin/reading.md and process/readings/E-0169-p5/reading.md."
margin: "S2 unknown. Prior E-0170 lock: +2.5 pp MATH, positive paired 95% lower bound, no resolved ZebraLogic or RULER loss; fin omitted RULER under G-99. experiments/E-0170/results/lock/LOCK170.json and experiments/E-0170/results/probes/fin.md."
units: "Historical development: 930 MATH and 546 ZebraLogic items × two seeds, already scored. Observed quad-vs-DB7 paired SEs 1.15 and 1.61 pp. Fresh S2 units and attainable paired SE unknown."
reserved: "S2 unknown. Separate S1 E-0172 audit: 441 MATH and 546 ZebraLogic with zero recorded E-0169 overlap; S2 reservation and human access history unknown. experiments/E-0172/results/lock/freshness172.json."
budget: "S2 GPU-hours unknown; standing cap 64 GPU-h per experiment unless approved. Fixed HX1017 widths, equal measured bytes including bookkeeping, 16,384-token generation cap, codec-oracle agreement and >=6,000 generated tok/s per RTX PRO 6000."
ceiling: "None known that excludes a useful S2 gain. On the stored DB7-width rows, restoring every nearest-correct answer that quad lost adds at most 3.39 pp MATH and 11.08 pp ZebraLogic for that hindsight rule. experiments/E-0170/results/fin/rows170.jsonl.gz."
```