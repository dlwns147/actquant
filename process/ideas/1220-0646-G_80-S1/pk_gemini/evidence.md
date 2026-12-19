# G-80 · S1 evidence sheet

## 1. Goal

- **G-80:** “단기적으로는 state 및 KV mixed precision 이 각각에서 기존 최신 최선 연구보다 좋은 모델링을 얻는 거임”
- **G-81:** “그 단기적인 목표로 state mixed precision 모델링이 기존 최신 최선 연구보다 더 좋게 나오는 거고”
- **G-89:** “그니까 정답률 자체를 쓰면 벤치마크에 너무 종속적이 잖아”
- **G-97:** “같은 비트에서 오차가 덜 쌓이도록 저장 방식 자체를 고치는 것 해도되는데 하드웨어 친화적이어야 됨”
- **G-99:** “RULER 를 왜재는거지 긴 입력태스크라서? 긴입력은 성능 차이 없는거 알잖아. 긴입력 태스크는 잠시 미루고 긴출력에 집중”

Source for the user’s words: `user_words.md`, G-80, G-81, G-89, G-97 and G-99.

**Verdict.** Generated-answer accuracy on MATH and ZebraLogic at equal bytes, two seeds, 16,384 generated tokens, with capped answers scored zero. The deliverable is an original benchmark-free per-head state-width cost, followed by an attention KV cost. Accuracy is reserved for verdicts and labeled diagnosis. The cost objective is free, including whether to use JSD. Forecasts must be frozen before checking predictions on held-out plans. Long-input scoring is deferred. `goal.md`, `goal_card.md`, `directives.md` D-151/D-152.

**S1 setting and budget.** Qwen3.5-4B, asymmetric-clipped AWQ W4, fixed K3 KIVI g128, PW-S8, real 128-token cache path, bf16 teacher and a state cap of **6,998,368 B per sequence**, nominally **4.45 bits/value**. Total budget **1,500 GPU-h**, at most **64 GPU-h per experiment**. The deployment bar is packed codec-oracle agreement and **≥6,000 generated tok/s per RTX PRO 6000**. The best whole-run figure in E-0163 p2 was 5,238 tok/s. `goal.md`, `goal_card.md`, `directives.md` D-151, `CHARTER.md` §5, `experiments/E-0163/results/probes/p2.md`.

**Design constraints.** Use complete byte-neutral per-head allocations, disjoint nonbenchmark calibration, paired selector uncertainty, frozen tie rules and a common fresh verdict set. Score each distinct allocation once, including published G7 and control picks. Quad is a secondary comparator conditional on its full ledger fitting and the primary trial remaining affordable. Stride-1 costing, costing from an all-2-bit base, head groups, gradient costs as the new method, eviction and shortened generation are out of scope. The later joint objective allows K and V widths of 4, 3 or 2 per attention layer and requires one joint search over the KV–state split across budgets and lengths. `goal.md`, `goal_card.md`, `directives.md` D-151/D-152.

## 2. Strongest existing method

**DB7**, the project DP over GGA’s 2K-calibrated Eq. 8, is the strongest published-model comparator on the S1 reference scoring path. A standalone SE for either accuracy is **unknown**. Paired item-clustered SEs are reported for contrasts. Equal measured packed peak and deployment qualification are **unknown** for the scored comparison. `experiments/E-0169/results/probes/p5.md`, `experiments/E-0169/results/probes/p4.md`, `experiments/E-0163/results/probes/p2.md`.

| Verdict set | DB7 MATH / ZebraLogic | Published GGA+PW rule G7 | DB7 − G7, pp ± paired SE |
|---|---:|---:|---:|
| E-0169 p5, 930 / 546 items × two seeds | 52.15% / 68.41% | 26.99% / 19.78% | +25.16 ± 1.27 / +48.63 ± 1.79 |
| E-0168 p4, separate 930 / 546 items × two seeds | 53.23% / 66.85% | 25.43% / 29.12% | +27.80 ± 1.25 / +37.73 ± 1.70, post hoc |

Sources: `experiments/E-0169/results/probes/p5.md`, `experiments/E-0168/results/probes/p4.md`, `experiments/E-0169/results/probes/p3.md`.

**Other published paths.** At nominal 5.79 bits/value, Eq. 8 DP scored 73.96% / 88.75%. STEP+PW trailed by 12.50 ± 2.34 / 19.58 ± 2.48 pp, and GGA+PW trailed by 1.46 ± 2.08 / 3.54 ± 1.55 pp. At nominal 6.44 bits/value, DP scored 74.17% / 88.12%. PACE-4/8 trailed by 10.00 ± 1.88 / 7.29 ± 2.05 pp, while GGA+PW led by an unresolved 2.08 ± 1.55 / 2.92 ± 1.41 pp. These runs used 120 items per task × four seeds. The scored PACE path changed prompt treatment and priced fp16 scales while using fp32. The STEP path had codec discrepancies, and a separate packed STEP+PW parity and timing probe produced no accuracy verdict. A faithful matched-peak verdict for these paths in S1 is **unknown**. PM-KVQ has no verified verdict in the S1 setting. `process/readings/E-0156-p3/reading.md`, `process/readings/E-0160-p1/reading.md`, `experiments/E-0164/results/probes/p1.md`, `CHARTER.md`.

## 3. Deficit, gains and ceilings

| E-0169 p5 | DB7 | HX1017 | DB7 − HX1017, pp ± paired SE | Simultaneous 95% interval |
|---|---:|---:|---:|---:|
| MATH | 52.15% | 66.24% | −14.09 ± 1.13 | [−16.99, −11.18] |
| ZebraLogic | 68.41% | 78.21% | −9.80 ± 1.37 | [−13.32, −6.28] |

Source: `experiments/E-0169/results/probes/p5.md`.

- **What HX1017 had.** It was an archived H7 allocation with layers 10–17 changed to HG7 widths and rebalanced. E-0165’s layer-17 head exchange was tested **on top of** HX1017. In E-0169, the empty-history selector picked the archived plan on 512 nonbenchmark DeepScaleR prompts × two seeds. Its missing-exit rate was 88.086%, versus 91.309% for DB7. Its lead over runner-up `d` was 0.586 pp, with paired SE **unknown**. S1 explicitly permits HX1017 as a control. The new cost cannot use benchmark correctness for selection or calibration. `experiments/E-0128/results/probes/p73.md`, `experiments/E-0165/results/probes/p2.md`, `process/readings/E-0169-p5/reading.md`, `goal.md`.
- **Gain within the same state cap.** HX1017 gained **+14.09 ± 1.13 pp MATH** and **+9.80 ± 1.37 pp ZebraLogic**. Its ledger was **6,997,856 B**, 512 B below DB7’s **6,998,368 B**. Matched packed peaks for this verdict are **unknown**. `experiments/E-0169/results/probes/p4.md`, `experiments/E-0169/results/probes/p5.md`.
- **Gain at fixed allocation and equal state-array bytes.** DB7+quad scored **68.44% / 70.70%**, gaining **+16.29 ± 1.15 pp** [14.03, 18.49] and **+2.29 ± 1.61 pp** [−0.82, 5.50] over nearest-rounding DB7. The final two-task rule passed, with a MATH gain and no resolved ZebraLogic loss. The original joint lock remained unresolved with RULER deferred. State arrays were **6,998,272 B** in both arms. Counting the reported 100 B per row of bookkeeping gives **6,998,372 B**, 4 B over the planner cap. The 96 B array-to-cap gap was unreconciled. Incremental bookkeeping, equal measured peak and full codec-oracle agreement remain unverified. Nearest/quad state-kernel times were **21.0/29.6 ms per step** and single engine windows were **3,648/2,768 tok/s**. Quad versus HX1017 was descriptively **+2.20 / −7.51 pp**, paired SE **unknown**. `experiments/E-0170/results/probes/fin.md`, `experiments/E-0170/results/fin/analysis170.json`, `process/readings/E-0170-fin/reading.md`.
- **Hindsight oracle.** Choosing HX1017 after seeing the verdict among the three tied conditional candidates gains the same **+14.09 / +9.80 pp** over the registered Eq. 8 tie-break. A paired DB7/quad restore-oracle gain is **unknown**. A separate higher-memory W4/K3 fp32-state reference in E-0156 scored **75.21% / 90.00%**, **+30.62 ± 3.26 / +67.08 ± 3.08 pp** over that experiment’s 4.45-bit DP. It had fp32 recurrent states and used a separate verdict set. `process/readings/E-0169-p5/reading.md`, `process/readings/E-0170-fin/reading.md`, `process/readings/E-0156-p3/reading.md`.
- **Bounds.** With all other outcomes fixed, correcting every DB7 cap gives at most **+46.45 / +29.85 pp**. For quad, the equivalent bound is **+28.71 / +17.49 pp**, and correcting only finished errors gives at most **+2.85 / +11.81 pp**. No known bound excludes a useful gain for S1. The historical E-0169 conditional selector’s simultaneous upper bounds versus SHAM were **+0.13 / +3.30 pp**, excluding its +4 pp target for that contrast. On the older E-0153 plan panel, the data-based and split-sample Spearman ceilings were **0.989** and **0.956** versus Eq. 8’s **0.638**, with detectable gain **0.26–0.27**. `process/readings/E-0169-p5/reading.md`, `process/readings/E-0170-fin/reading.md`, `experiments/E-0153/results/probes/p4.md`.

## 4. Raw paired cases

The archived extractor takes the first two discordant item IDs in sorted order **in each direction** for each of three plan pairs, on MATH seed base **162001**. The local extract contains both cases drawn for **DB7 wrong / HX1017 right**. The other ten entries cover the reverse direction or SHAM contrasts. The pooled verdict implies at least **262 MATH** and **107 ZebraLogic** item-seed wins in the requested direction. Additional raw excerpts are **unknown** from the accessible workspace. The full score directory is recorded on gs15 at `/SSD/actquant_rloop/E-0169/p4/score`. `experiments/E-0169/code/pairs12_169_p4.py`, `experiments/E-0169/results/probes/p5.md`.

| Item ID | Input, shortened | DB7 output and recorded signals | HX1017 output and recorded signals |
|---|---|---|---|
| `mathtrain\|algebra\|1026` | Ball height \(y=-4.9t^2+3.5t+5\). Give the time to ground as a common fraction. | Reaches \(10/7\), then “One more check on the arithmetic.” Capped, 33,230 characters, scored wrong. | Discards the negative root and ends with `\boxed{\frac{10}{7}}`. Finished, 16,557 characters, scored correct. |
| `mathtrain\|algebra\|1083` | Ball height \(y=-6t^2-10t+56\). Give the time to ground to the nearest hundredth. | Reaches \(7/3\) and 2.33, checks the wording and starts a physical-sense check. Capped, 35,730 characters, scored wrong. | Rounds \(7/3\) to 2.33 and ends with `\boxed{2.33}`. Finished, 25,950 characters, scored correct. |

Full paths: [output excerpts](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0169/results/p5/pairs12_169.txt), [input manifest](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0169/results/lock/MATH_MANIFEST169.json). Per-token signals and per-item state costs are **unknown**.

## 5. Where the loss sits

**Task and outcome.** DB7 → HX1017 cap share fell **46.45% → 31.67%** on MATH and **29.85% → 20.15%** on ZebraLogic. Accuracy among finishes changed **97.39% → 96.93%** and **97.52% → 97.94%**. All 12 saved discordances had a capped loser, in both directions. Aggregate cap and finished-wrong shares account for the net gap. Paired transitions for the full verdict are **unknown**. `experiments/E-0169/results/p5/cap_table.md`, `process/readings/E-0169-p5/reading.md`.

| MATH A0 output-length stratum | Items | Accuracy DB7 → HX1017 | Cap share DB7 → HX1017 |
|---|---:|---:|---:|
| 2–4K | 118 | 80.51 → 91.95% | 19.49 → 7.63% |
| 4–8K | 581 | 56.88 → 71.94% | 41.31 → 25.39% |
| 8–12K | 184 | 29.08 → 43.21% | 69.57 → 54.89% |
| 12–16K | 47 | 12.77 → 21.28% | 87.23 → 78.72% |

**ZebraLogic grid accuracy, DB7 → HX1017.** Lower on 2×2 (100 → 98.75%), 2×3 and 2×4 (both 97.5 → 95%). Higher on 2×5 (92.5 → 95%), 2×6 (87.5 → 92.5%), 3×2 (96.25 → 97.5%), 3×3 (82.5 → 93.75%), 3×4 (63.75 → 82.5%), 3×5 (42.86 → 71.43%), 3×6 (30 → 50%), 4×2 (81.25 → 93.75%), 4×3 (56.25 → 73.75%), 4×5 (50 → 100%, one puzzle), 5×2 (46.25 → 73.75%), 5×3 (18.75 → 37.5%), 6×2 (16.25 → 46.25%) and 6×3 (0 → 8.33%). Both arms scored zero with 100% caps on 4×6, 5×5, 5×6, 6×4, 6×5 and 6×6. Bin and grid SEs are **unknown**. `experiments/E-0169/results/p5/analysis169.json`.

**Codec and state.** Quad reduced DB7 caps by **17.74 / 12.36 pp** and increased unconditional finished-wrong share by **1.45 / 10.07 pp**. On ZebraLogic the latter offset about **81%** of the completion gain. Finished accuracy for nearest/quad/iid was **97.39/96.00/96.13%** on MATH and **97.52/85.68/81.90%** on ZebraLogic. Forced-replay squared state error across 491 two-bit heads fell **23.8/29.2%** on ZebraLogic and **21.6/30.1%** on DeepScaleR at writes 255/511. At write 63 it rose **0.7/5%**, respectively. Removing the 20 worst baseline heads left **10.2–14.7%** late reductions. Replay sampling SE is **unknown**. `process/readings/E-0170-fin/reading.md`.

**Layer, KV setting and flat results.** In the historical H7 ablation, the layers 10–17 transplant scored **55.8% MATH** versus **37.9%** for H7, **+17.9 ± 2.2 pp**. A layer-0-only transplant scored **32.5%**, **−5.4 ± 2.2 pp**. Forced-text drift at L22 H16 was close for DB7 and HX1017, with log scale-proxy slopes **+2.30 ± 0.65** and **+2.28 ± 0.64** per 1K tokens and no paired interval. E-0155 replay scores with K3 on/off had Spearman **0.997** for distance and **0.992** for ΔNLL. E-0168 post-hoc seed splits preserved the pooled directions. RULER was flat at **91.17–91.33%** in E-0168 and deferred in E-0169/E-0170. `experiments/E-0128/results/probes/p73.md`, `process/readings/E-0158-p1/reading.md`, `process/readings/E-0155-p2/reading.md`, `experiments/E-0168/results/probes/p4.md`, `experiments/E-0169/results/probes/p5.md`, `experiments/E-0170/results/probes/fin.md`.

## 6. Failed attempts and unresolved results

| Attempt | Recorded outcome | File |
|---|---|---|
| Growth-bounded drift allocation A1 | 51.29% / 65.48%, **−1.94 ± 0.98 / −1.37 ± 1.22 pp** vs DB7. Its sham scored 55.75% / 67.77%. | `experiments/E-0168/results/probes/p4.md` |
| Whole-plan replay allocation B1 | 54.62% / 68.59%, **+1.40 ± 1.01 / +1.74 ± 1.19 pp** vs DB7, unresolved. | `experiments/E-0168/results/probes/p4.md` |
| Conditional exit selector | DB7, RS and HX1017 tied at 869/1,024 missing exits. Eq. 8 chose DB7, so A1−DB7 was exactly zero. Forecast **55.3 ± 3 pp** MATH missed **52.15%**. Empty-history control won. | `experiments/E-0169/results/probes/p5.md`, `process/readings/E-0169-p5/reading.md` |
| Rank-1 lost-update carry | **44.6%** pooled energy reduction versus the frozen **50%** gate. Generated-answer score **unknown**, arm dropped. | `experiments/E-0169/results/probes/p1.md` |
| Whole-plan replay ordering | p1 stopped on a nonzero fp32 self-distance. p2 ran and scored Spearman **0.715** versus Eq. 8 **0.638**, difference **+0.077** [−0.146, +0.357]. | `experiments/E-0155/results/probes/p1.md`, `process/readings/E-0155-p2/reading.md` |
| Horizon correction and 16K Eq. 8 | **−8.75 ± 2.04** and **−18.75 ± 2.62 pp** MATH versus 2K Eq. 8 at 4.45 bits/value. | `process/readings/E-0155-p2/reading.md`, citing E-0138 p1 |
| STEP and PACE prices at 4.45 bits/value | **−32.92 ± 3.41 / −22.92 ± 2.87 pp** and **−32.71 ± 3.23 / −22.92 ± 2.87 pp** versus that panel’s DP. These runs transplanted prices into PW-S8. | `process/readings/E-0156-p3/reading.md` |
| Fresh iid dither at fixed DB7 allocation | **64.03% / 64.65%**, **+11.88 ± 1.13 / −3.75 ± 1.51 pp** versus nearest rounding. | `experiments/E-0170/results/probes/fin.md`, `process/readings/E-0170-fin/reading.md` |

The HX1017 verdict gain remains unexplained. E-0165’s **−31×10⁻⁶** [−70, +7] ×10⁻⁶ teacher-distance result was for a further exchange **relative to HX1017 itself**, so it supplies no DB7–HX1017 replay contrast. Quad’s **+16.29 pp** MATH gain exceeded its frozen **+1 to +5 pp** forecast. E-0169 ordering errors for Eq. 8 / A.md / rival-only were **0.633/0.300/0.233** on MATH and **0.500/0.433/0.367** on ZebraLogic. A.md and the rival tied on resolved pairs at **0.273** and **0.333**. `experiments/E-0165/results/probes/p2.md`, `process/readings/E-0170-fin/reading.md`, `experiments/E-0169/results/probes/p5.md`.

## 7. Papers

- **GGA+PW-S8.** A two-stage global DP chooses recurrent-state head widths and FP16 pivots by minimizing squared quantization residuals weighted by squared writeback adjoints from 32 × 2,048 calibration tokens. PW-S8 buffers recent writes. On Qwen3.5-4B, **69.83% vs 63.67%** seven-task macro accuracy for STEP@4+PW-S8, **+6.16 pp**, at **5.784 vs 5.790 resident bits/value**. The paper uses a 100K generation cap. `process/frontier.md`. [GGA paper, Tables 7 and 13](https://arxiv.org/html/2610.39931v1)
- **PACE-4/8.** Within each layer, promotes the quarter of heads with highest estimated retained rounding error to 8 bits. Its decay-only estimate is \(e_h/(1-a_h^{2d_P})\), with rounding every \(d_P\) tokens and buffered intervening writes. On Qwen3.5-4B at **6.44 bits/value**, INT8-buffer PACE scored **62.6 vs 58.2** MATH-500 and **80.8 vs 79.9** five-task average against DAMP INT4. The paper used greedy decoding and a **1,024-token** MATH-500 cap. `process/frontier.md`. [PACE paper, §§3, 6 and 7](https://arxiv.org/html/2610.29545v1)
- **Corrected Fisher.** Chooses per-head channel capacity by minimizing Fisher discard cost weighted by a finite-window correction based on each head’s estimated memory length. On GDN-1.3B at **30% kept**, 2K-calibrated retrieval was **38.88 vs 33.80** for ordinary Fisher, with 32K Fisher at **38.86**. In its 4-bit GGA side test, squared window correction raised average retrieval **35.22 → 36.63** and RULER-2K **41.59 → 45.78** at the same bit budget. `process/frontier.md`. [Corrected Fisher paper, §§3–5](https://arxiv.org/html/2612.12939v1)

## 8. Frozen trial facts

- **Smallest useful gain.** The new S1 margin is **unknown**. E-0170 locked **+2.5 pp on MATH**, a positive MATH lower interval bound and no resolved loss on the guard tasks. Its final brief retained ZebraLogic and deferred RULER. E-0169 separately recorded a **+4 pp versus SHAM** target. These are historical gates for different contrasts. `goal.md`, `experiments/E-0170/results/lock/LOCK170.json`, `experiments/E-0170/calls/exec_fin.PROMPT.md`, `experiments/E-0169/results/probes/p5.md`.
- **Development units.** E-0169 scored **930 MATH + 546 ZebraLogic items × two seeds**, also used in E-0170. E-0168 used separate IDs with the same counts and stratum mix. S1 also calls for disjoint nonbenchmark calibration. The new S1 development counts are **unknown**. `experiments/E-0169/results/probes/p3.md`, `experiments/E-0169/results/probes/p5.md`, `experiments/E-0170/results/probes/fin.md`, `goal.md`.
- **Reserved units.** S1 specifies unused A0-screened MATH and fresh unique ZebraLogic. A locked manifest, counts and unread status are **unknown**. E-0169 p3 documents 1,469 newly screened MATH candidates in the four eligible bins, of which 876 were drawn, leaving 593 at that audit stage. It reports zero fresh puzzles in the public ZebraLogic stock. `goal.md`, `experiments/E-0169/results/probes/p3.md`.
- **Budget and paired SE.** The trial-specific GPU allocation and achievable SE are **unknown**. The ceiling is **64 GPU-h**. E-0169 projected **0.00090 GPU-h per generation** on the real chunk path, about **2.66 GPU-h per plan** at its two-task, two-seed counts. Across its nonidentical reported contrasts, paired SEs were **1.06–1.27 pp MATH** and **1.21–1.79 pp ZebraLogic**. With the locked critical value **2.576**, those correspond to simultaneous interval half-widths of roughly **2.73–3.27** and **3.12–4.61 pp**. `directives.md` D-151, `experiments/E-0169/results/probes/p4.md`, `experiments/E-0169/results/probes/p5.md`.

```evidence
deficit: "DB7 52.15% vs HX1017 66.24% MATH, −14.09 ± 1.13 pp; 68.41% vs 78.21% ZebraLogic, −9.80 ± 1.37 pp; paired item-clustered SE, experiments/E-0169/results/probes/p5.md"
equal_budget_gain: "Same nominal cap, HX1017 over DB7 +14.09 ± 1.13 / +9.80 ± 1.37 pp at 6,997,856 vs 6,998,368 B, E-0169 p4/p5; exact equal measured runtime memory unknown. Quad +16.29 ± 1.15 / +2.29 ± 1.61 pp at equal array bytes, full reported ledger 4 B over cap, E-0170 fin reading"
margin: "New S1 margin unknown. Historical E-0170 +2.5 pp on MATH with guard; E-0169 +4 pp versus SHAM"
units: "Development evidence uses E-0169/E-0170 common 930 MATH + 546 ZebraLogic items × two seeds; E-0168 separate IDs; new S1 counts unknown"
reserved: "Unused A0-screened MATH and fresh unique ZebraLogic specified in goal.md; locked counts and unread confirmation status unknown"
budget: "1,500 GPU-h total and 64 GPU-h per experiment, D-151; new S1 lock unknown. E-0169 projection ~2.66 GPU-h per two-task plan; historical paired SE 1.06–1.27 pp MATH and 1.21–1.79 pp ZebraLogic"
ceiling: "None known that excludes a useful S1 gain. Correcting all caps with other outcomes fixed bounds DB7 at +46.45/+29.85 pp and quad at +28.71/+17.49 pp, E-0169 p5 and E-0170 fin readings"
```