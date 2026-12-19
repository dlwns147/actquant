I've read the goal, charter, directives, E-0168 to E-0172 and the frontier table. I'm writing the sheet now. Evidence for the 12 paired cases and the E-0172 selector result is thin, and I mark those gaps below.

# Evidence sheet — G-80, plan 1220-0719-G_80-S1

All paths are under `/login2-data/leesangjun/SJ/actquant/rloop` unless stated otherwise.

## 1. Goal
- **User words that set it.**
  - G-80: "단기적으로는 state 및 KV mixed precision 이 각각에서 기존 최신 최선 연구보다 좋은 모델링을 얻는 거임" (`process/goal_sources.md`; the copy here is `user_words.md`).
  - G-81: "그 단기적인 목표로 state mixed precision 모델링이 기존 최신 최선 연구보다 더 좋게 나오는 거고".
  - G-94: "왜 모델링안하냐고".
  - G-97: "같은 비트에서 오차가 덜 쌓이도록 저장 방식 자체를 고치는 것 해도되는데 하드웨어 친화적이어야 됨".
  - G-99: "긴입력 태스크는 잠시 미루고 긴출력에 집중".
  - G-104 (computed-rounding ideas): "다양한 라운딩 계산 아이디어도 더 시도해봐".
- **Final score** (`goal_card.md`): generated accuracy on MATH + ZebraLogic, 16,384-token cap, two seeds, at equal bytes. Capped answers score 0 (`E-0169/results/probes/p4.md`).
- **Roles of accuracy and RULER.**
  - Accuracy is the verdict only. It never defines, fits or calibrates the cost (G-89, D-151).
  - RULER-hard is deferred (G-99), so every RULER field reads "not measured".
- **Setting** (`goal.md`): Qwen3.5-4B, asymmetric AWQ W4, K3 g128, PW-S8 nearest, real 128-token cache path, bf16 teacher.
- **State budget:** 6,998,368 B, nominally 4.45 bits per value (`E-0169/results/probes/p4.md`).
- **Constraints.**
  - D-151: engine at least 6,000 tok/s per RTX PRO 6000 (about 4,000 now; the E-0170 windows ran 2,768–3,648).
  - Hardware-friendly codec (G-97).
  - 64 GPU-h per experiment (CHARTER §5). The 1500 GPU-h total was removed on 12-11.
  - Never shorten generation.
  - D-152: every model, including Eq. 8, is prediction-checked on held-out plans with forecasts frozen first.
  - Dropped: stride-1 costs, 2-bit-base costs, head groups, gradient costs as our method, JSD as the required score, rank-1 carry, golden-ratio and fixed subtractive dither (`goal_card.md`).

## 2. Strongest existing method
- **Published method:** GGA+PW-S8 (arXiv:2610.39931) is the strongest. At this budget it is the "G7" allocation. G7 was run in our setting and scored 26.99 MATH / 19.78 Zebra (`E-0169/results/probes/p5.md`).
- **Strongest run in our setting:** DB7, the Eq. 8 DP over GGA's 2K cost, is the incumbent (`goal_card.md`).
  - E-0169 p5, fresh set, 930 MATH and 546 Zebra items × 2 seeds: DB7 52.15 % MATH (cap share 46.45 %) and 68.41 % Zebra (cap share 29.85 %).
  - E-0168 p4, earlier panel: DB7 53.23 % / 66.85 %.
- **Other runs in our setting** (E-0168 p4, `process/readings/E-0168-p4/reading.md`; E-0169 p5):

| Plan | MATH | Zebra |
|--|--|--|
| G7 | 25.43 | 29.12 |
| G7, fresh set | 26.99 | 19.78 |
| A1 | 51.29 | 65.48 |
| A1sham | 55.75 | 67.77 |
| B1 | 54.62 | 68.59 |
| SHAM, fresh | 54.78 | 68.41 |
| RS, fresh | 53.55 | 69.32 |

- **STEP+PW and PACE-4/8:** 7–20 points below the DP at 5.79 bits (E-0156 p3: DP 73.96 MATH / 88.75 Zebra; STEP+PW −12.50 on MATH). I did not open the PACE rows.
- **KV side:** uniform K3 (KIVI g128). I did not open any KV-only result.
- **Standard errors:** paired, item-clustered, two seeds averaged within item, 4,000 bootstrap resamples. Units are accuracy percent and pp.

## 3. Deficit
- **Score lost.** DB7 loses to HX1017 on the same fresh items (`E-0169/results/probes/p5.md`):

| Task | HX1017 | DB7 | HX1017 − DB7 (paired SE) | Simultaneous 95 % | Cap share |
|--|--|--|--|--|--|
| MATH | 66.24 | 52.15 | +14.09 ± 1.13 pp | [11.18, 16.99] | 31.67 vs 46.45 |
| Zebra | 78.21 | 68.41 | +9.80 ± 1.37 pp | [6.28, 13.32] | 20.15 vs 29.85 |

- **Cost of the gap.** HX1017 costs 5.3846 under Eq. 8 against DB7's 1.8681 (about 2.88×). It uses 6,997,856 B against 6,998,368 B.
- **Where the gap sits.** Accuracy among finished items is the same for all non-G7 plans: 96.7–97.4 % MATH, 97.5–97.9 % Zebra. The whole difference is cap share (`cap_table.md`).
- **What the reference has that we may not use.**
  - HX1017 was chosen by the empty-history selector on calibration prompts. It was the matched control and was never registered as a remedy (p5 reading).
  - "Older accuracy-based selection" is recorded in HX1017's lineage (`process/readings/E-0165-p2/reading.md`). This must not become a calibration input (G-89).
  - Bf16 original-model and fp32-state teachers exist only as replay teachers. No original-model accuracy is on record.
  - Nothing else is recorded. The published GGA paper's 100K-cap protocol differs from ours (G-48/exec_p59). I did not open its result.
- **Gain at equal budget.** Equal state bytes, K3, same codec.
  - HX1017 over DB7: +14.09 / +9.80 pp (above). The selection was a 0.586 pp lead over runner-up d, with no paired SE.
  - Subtractive quad dither on DB7, fixed allocation (`process/readings/E-0170-fin/reading.md`, `E-0170/results/probes/p1.md`):
    - MATH 52.15 → 68.44, +16.29 pp (SE 1.15, CI [14.03, 18.49]).
    - Zebra 68.41 → 70.70, +2.29 pp (SE 1.61, CI [−0.82, 5.50]).
    - Hardware-friendliness is open: all measured engine windows miss 6,000 tok/s, and the full codec oracle did not pass (see Failed attempts).
  - Fresh iid dither: MATH +11.88 pp (SE 1.13); Zebra −3.75 pp (SE 1.51).
  - Quad dither versus HX1017: +2.20 MATH and −7.51 Zebra pp, descriptive, with no paired SE. Both allocation and codec differ. Their gains are not shown to add.
  - SHAM and RS beat DB7 by less than 2 SE (SHAM −2.63 ± 1.07 pp; RS −1.40 ± 1.06 pp, both as A1−x on MATH).
- **Oracle gains.** Hindsight, with no bound on what can be reached.
  - Perfect correction of every DB7 cap gives at most +46.45 MATH / +29.85 Zebra.
  - Quad leaves at most +28.71 / +17.49 by the same rule.
  - Correcting only quad's finished errors gives +2.85 / +11.81.
  - The empirical plan-choice oracle among the three tied candidates is HX1017 (`E-0169-p5/reading.md`).
- **Known ceiling that excludes a useful gain:** none found. E-0170's ceilings are loose caps rather than exclusions.
- **Forecast failures** (D-152):
  - A.md predicted A1 at 55.3 ± 3 MATH (observed 52.15) and the control at 54.2 (observed 66.24).
  - The dither forecast was +1–5 pp MATH (observed +16.29).

## 4. Raw cases
- **Rule that exists.** `E-0169/results/p5/pairs12_169.txt` draws, on MATH seed 162001 only, the first two items in id order for each direction of the pairs A1–A1c, A1–SHAM and A1c–SHAM. That is 3 × 4 = 12 outputs.
- **What the rule gives for our deficit.** It contains only 2 cases where DB7 fails and HX1017 succeeds. A1 is DB7 and A1c is HX1017.
- **Why the 12 are not DB7 vs HX1017.** The other pairs involve SHAM, or have DB7 winning. The 12 are therefore not 12 DB7-fail / HX1017-succeed cases. The full paired rows exist only at gs15 `/SSD/actquant_rloop/E-0169/p4/p5out/rows169.jsonl`. I did not open them, so I cannot draw the 12.
- **Only cases found: 2 of 12.**
  - Items in `E-0169/results/p5/pairs12_169.txt`, MATH seed 162001, gold in brackets.
  - **mathtrain|algebra|1026** [10/7]:
    - HX1017 finished at 16,557 chars with boxed 10/7.
    - DB7 hit the cap at 33,230 chars, still rechecking "Wait, let's check if there is any tricky wording…" and "One more check on the arithmetic".
    - The outputs part at the mid-answer re-check, not at any shown error.
  - **mathtrain|algebra|1083** [2.33]:
    - HX1017 finished at 25,950 chars with boxed 2.33.
    - DB7 hit the cap at 35,730 chars, repeating "Wait, is the rounding requested for the time…" and "Let's check if the result makes physical sense".
- **Opposite-direction cases.** For contrast, items 1003 and 1037 have DB7 right (finished, 6,532 and 20,144 chars) and HX1017 capped (42,197 and 40,067 chars).
- **Recorded signals at the divergence.** No logits, token-level margins or state-error values are stored for these pairs. The only signals are character length, the cap flag and the gold answer. In E-0168's pairs, 11 of 12 losers were capped. In E-0169 p5 all 12 selected discordant outputs had a capped loser.
- **Full paths.** `experiments/E-0169/results/p5/pairs12_169.txt`, `analysis169.json` and `cap_table.md`; `experiments/E-0168/results/pairs12.md` (cited in the E-0168 reading, which sits under `process/readings/E-0168-p4/results/`; I did not open it).
- **No 12 cases were drawn by a stated rule from the full rows.** Zebra paired outputs: unknown.

## 5. Where the loss sits
**Task and cap** (E-0169 p5, `cap_table.md`):

| Plan | MATH cap | Zebra cap |
|--|--|--|
| G7 | 72.20 | 75.37 |
| DB7 | 46.45 | 29.85 |
| HX1017 | 31.67 | 20.15 |

**MATH length bin** (A0 bins, HX1017 vs DB7 accuracy; leads of 11.4, 15.0, 14.1 and 8.5 pp, with no bin SEs):

| Bin | HX1017 | DB7 |
|--|--|--|
| 2–4K | 91.9 | 80.5 |
| 4–8K | 71.9 | 56.9 |
| 8–12K | 43.2 | 29.1 |
| 12–16K | 21.3 | 12.8 |

- Items per bin: 118 / 581 / 184 / 47.

**Zebra grid:**
- HX1017 wins at 3×3 (93.8 vs 82.5), 4×2, 4×3, 5×2 (73.8 vs 46.2) and 6×2.
- It is lower on small cells 2×3 and 2×4 (95.0 vs 97.5).

**Other factors on record:**
- Finished-answer accuracy is flat across non-G7 plans. The HX1017 − DB7 gain is 14.78 pp of caps less 0.69 pp of finished-wrong shift on MATH, and 9.71 + 0.09 pp on Zebra.
- RULER-hard is flat: all arms scored 91.2–91.3 % in E-0168 (a deferred guard).
- **Quad dither vs DB7:**
  - Cap share is 17.74 pp lower on MATH and 12.36 pp lower on Zebra.
  - Finished-but-wrong answers are up 1.45 pp on MATH and 10.07 pp on Zebra. The latter offsets about 81 % of the Zebra completion gain.
  - Finished-item accuracy is 97.39 / 96.00 / 96.13 % MATH and 97.52 / 85.68 / 81.90 % Zebra for DB7 / quad / iid.
- **Replay** (quad vs nearest, 491 two-bit heads): state error is 23.8 / 29.2 % lower on Zebra and 21.6 / 30.1 % lower on DeepScaleR at writes 255 / 511, but 0.7–5 % higher at write 63.
- **Calibration selector** (empty history): HX1017 88.09 % missing exits vs DB7 91.31 %.
  - The conditional (midpoint) rule tied DB7, RS and HX1017 at 869 / 1,024 missing exits.
  - Paired SE against DB7: RS 0.60 pp, HX1017 0.79 pp.
- **Ordering of plans** (15 pairs):

| Error rate | Eq. 8 | A.md | Rival / prior-only |
|--|--|--|--|
| MATH | 0.633 | 0.300 | 0.233 |
| Zebra | 0.500 | 0.433 | 0.367 |

- **System part:** the state-norm drift of DB7 appeared on forced text in E-0157; I did not open its numbers.
- **Not on record:** breakdowns by budget, KV level and model. E-0170 and E-0169 used one allocation and one budget.

## 6. Failed attempts
- **A1 conditional exit-survival selector** (E-0169 p4/p5): it picked DB7 by Eq. 8 tie-break, so its gain against DB7 is 0 by construction. The control picked HX1017. A1 − SHAM was −2.63 ± 1.07 MATH and 0.00 ± 1.28 Zebra. `advance=false`. The conditional advantage is retired (`E-0169/results/probes/p5.md`).
- **E-0168 A1** (growth-bounded allocation): 51.29 / 65.48, A1 − sham −4.46 ± 1.02 MATH [−7.06, −1.86] (`process/readings/E-0168-p4/reading.md`).
- **E-0168 B1** (whole-plan replay): +1.40 ± 1.01 MATH and +1.74 ± 1.19 Zebra over DB7, inside 2 SE. Its MATH simultaneous interval [−1.19, +3.984] just excludes +4 pp.
- **B1 rank-1 carry** (E-0169 p1): the gate failed at 44.6 % against a frozen 50 % (`process/readings/E-0169-p5/reading.md`). Dropped (DEC-1220-a).
- **E-0165 p2 K4 retained-response price** (HX1017's frozen pair): its gain was +2.69e-3 and Eq. 8 opposed it at −3.79e-3, but whole-plan replay showed no gain (−31e-6 [−70e-6, +7e-6]). K4 retired (`process/readings/E-0165-p2/reading.md`).
- **E-0155, E-0154:** plan-ordering by whole-plan replay and by live C_w.
  - E-0154 p1: C_w Spearman 0.681 vs Eq. 8 2K 0.638, unresolved (memory note).
  - E-0155 p2: K3-on replay-distance Spearman 0.715 on 210 pairs (reading's CI cut off in my read).
- **Never explained.**
  - Why HX1017 beats DB7: "The cause of the selector reversal remain[s] decision-relevant" (p5 reading).
  - Why the Zebra gain of quad is mostly wrong finishes.
  - The 55,986,944-bit planner cap versus the measured 55,986,176 bits plus bookkeeping (`E-0170-fin/reading.md`).
  - HX1017's 2.88× Eq. 8 cost with the better score.
  - The quad dither's complete codec oracle did not pass (116,608 / 118,016 unequal full-reference values for quad / iid).
- **E-0172 p1 (this cycle's inputs): no result yet.** `experiments/E-0172/report.md` is a title only. `status` and `p1.md` are unknown. The pool and selector pick for the new calibration prompts are therefore unknown.

## 7. Papers
Setting and numbers are from `process/frontier.md`, which carries the warning "check against the PDF before using one in a proof". I did not open the PDFs.

**Strongest applicable (two):**
1. **GGA + pure-write window PW-S8** (arXiv:2610.39931, 2026-10).
   - **What it decides:** per-head widths by a global DP with FP16 pivots, plus a buffer.
   - **Objective:** Eq. 8, C(u,b) = (2N_u)⁻¹ Σ_t ‖G^wb(u,t) ⊙ ΔS^(b)(u,t)‖²_F, with the adjoint G^wb(u,t−1) = AᵀJ. Calibration is 32 × 2,048 tokens with backprop.
   - **Gain:** Qwen3.5-4B seven-task macro 69.83 % vs 63.67 % for STEP@4+PW-S8; 9B 78.63 vs 70.02.
   - **Bits:** 5.784 vs 5.790 resident bits per value.
   - **Limit stated:** diagonal single-write costs on an unquantized trajectory, with no cross-write terms.
2. **PACE** (arXiv:2610.29545, 2026-10).
   - **What it decides:** which heads get 8 bits, the top quarter by E_h ≈ e_h / (1 − a_h^{2dP}), with writes buffered.
   - **Gain:** Qwen3.5-4B at 6.44 b/value, MATH-500 62.6 vs 58.2 for DAMP INT4.
   - **Limit stated:** decay only; thinking disabled and math decode capped at 1,024 tokens.
   - STEPQuant (arXiv:2609.38169) ranks third in `frontier.md`. It loses to GGA on 4B (63.67 vs 69.83).

**Recent alternative (one):** LeapQuant (arXiv:2609.38166, 2026-09), a codec change that fits G-97.
- **What it decides:** it quantizes once per p = 16 window and carries r = 4–6 FP16 low-rank "compensator tokens" plus a quantized residual.
- **Error model:** E_t = Diag(α_t)E_{t−1} − w_t(E_{t−1}ᵀb_t)ᵀ + ε_t.
- **Gain:** at 4 b average 78.3 vs 84.0 for FP32; best baseline 45.0.
- **Limits:** no comparison with STEPQuant, DAMP or GGA; no allocation model.
- Other recorded alternatives: LoReS (arXiv:2611.01864, promote slow-decay heads at 5.0 effective bits) and DAMP (arXiv:2608.27513).

## 8. Frozen before anyone invents
**Smallest useful gain: +2.5 pp.**
- Reason: the E-0170 fin brief's two-task criterion, with no resolved loss on the other task.
- The E-0168 / E-0169 remedies used +4 pp over the sham.
- The +2.5 pp margin is quoted from the E-0170 fin reading; the original brief was not opened.
- The user gave no number.

**Development units.**
- The fresh manifests E-0172 p1 builds: MATH 930 unused A0-screened items with the E-0168 length-bin mix, ZebraLogic 546 freshly generated unique puzzles, 2 seeds each (172001 / 172002).
- Calibration: 512 new DeepScaleR prompts disjoint from E-0169's and from every benchmark.
- Pool: at least 16 byte-neutral plans at 6,998,368 B.
- Reason: this is the E-0172 brief. The `all_fresh` audit passing is unknown.

**Reserved for later confirmation (nobody has read them): unknown.**
- The E-0172 report is empty, so I cannot name them.
- E-0169's 930 / 546 manifests are spent: they are read as development in E-0170 and E-0171.
- No untouched confirmation manifest is established (p5 reading, `E-0170-fin/reading.md`).

**Budget.**
- E-0172: 30 of 64 GPU-h on gs15 GPUs 1–7; GPU 0 belongs to E-0171.
- E-0169 spent about 46 of 64 after its queue.
- A verdict on 5 plans over 930 + 546 items × 2 seeds is about 13.3 GPU-h (0.0009 GPU-h per generation) (`E-0169/results/probes/p4.md`).

**Paired SE reachable.**
- 1.1–1.4 pp per contrast on 930 MATH / 546 Zebra items × 2 seeds (observed in E-0169 and E-0170).
- The simultaneous critical value is 2.576 for five contrasts per task.
- The smallest difference resolvable is therefore about 2.9 pp MATH and 3.5 pp Zebra.
- That is above a +2.5 pp margin for Zebra. Equal-size fresh sets give the same SEs, so +2.5 pp is not simultaneously resolvable at this size. I computed that line; no record states it.

```evidence
deficit: "DB7 52.15 / 68.41 vs HX1017 66.24 / 78.21 (MATH / Zebra %), −14.09 ± 1.13 and −9.80 ± 1.37 pp paired SE, experiments/E-0169/results/probes/p5.md"
equal_budget_gain: "DB7 + subtractive quad dither +16.29 ± 1.15 pp MATH, +2.29 ± 1.61 pp Zebra (fixed allocation, equal 55,986,176 state bits; engine 2,768 tok/s vs 3,648 nearest; codec oracle not passed), process/readings/E-0170-fin/reading.md; HX1017 over DB7 +14.09 / +9.80 pp at 6,997,856 vs 6,998,368 B, experiments/E-0169/results/probes/p5.md"
margin: "+2.5 pp on both tasks with no resolved loss on the other (E-0170 fin brief, quoted in its reading; +4 pp in E-0168/E-0169 remedy trials); user gave no number"
units: "E-0172 p1: fresh MATH 930 + ZebraLogic 546 items x 2 seeds (172001/172002), 512 new DeepScaleR calibration prompts, >= 16-plan pool at 6,998,368 B; freshness audit and pool status unknown (E-0172 report is empty)"
reserved: "unknown: no untouched confirmation manifest is recorded; E-0169's 930/546 are spent as development"
budget: "E-0172 30 of 64 GPU-h; a 5-plan verdict about 13.3 GPU-h; smallest resolvable difference about 2.9 pp MATH / 3.5 pp Zebra at SE 1.1-1.4 and critical value 2.576"
ceiling: "none known (loose caps only: cap-share ceilings of +46.45 MATH / +29.85 Zebra for DB7, +28.71 / +17.49 for quad, E-0169-p5 and E-0170-fin readings)"
```
