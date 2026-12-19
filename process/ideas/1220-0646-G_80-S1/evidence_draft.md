# Evidence sheet: G-80, plan S1 (idea cycle 1220-0646-G_80-S1)

Coverage limits: I opened only the records named below. For the `frontier.md` rows, section 7 gives only the row I could read in full. The ceiling rests on `E-0170-fin/reading.md` alone. Items I could not read from a record are marked `unknown`.

## 1. Goal
- **User's words that set it.** G-80 (12-18 04:1x): "단기적으로는 state 및 KV mixed precision 이 각각에서 기존 최신 최선 연구보다 좋은 모델링을 얻는 거임". G-81 narrows it: "그 단기적인 목표로 state mixed precision 모델링이 기존 최신 최선 연구보다 더 좋게 나오는 거고". Source: `user_words.md`.
- **Later user words that bind this goal:**
  - G-89: accuracy never defines or calibrates the cost.
  - G-97: a hardware-friendly codec change at equal bits is allowed.
  - G-99: "긴입력 태스크는 잠시 미루고 긴출력에 집중".
- **Final score.** Generated accuracy on MATH and ZebraLogic. The cap is 16,384 tokens, there are two seeds, and a capped answer counts as wrong. Source: `goal_card.md`, `directives.md` (D-151).
- **Setting.**
  - Model and quantization: Qwen3.5-4B, AWQ W4, K3 g128, PW-S8.
  - Cap: 6,998,368 B.
  - Cache and teacher: real 128-token cache path, bf16 teacher.
- **Budget.** 1500 GPU-h total and 64 GPU-h per experiment (`directives.md` D-151, `CHARTER.md` §5).
- **Constraints.**
  - Packed engine at ≥ 6,000 tok/s per RTX PRO 6000. It is now about 4,000 and is a later condition.
  - Dropped: stride 1, 2-bit-base costs, head groups, gradient as our method, JSD as the required score.
  - RULER is not measured (G-99).

## 2. Strongest existing method, run faithfully
- **DB7** is the DP over GGA's 2K Eq. 8, run in our setting.
  - E-0169 p5: 52.15 % MATH (cap share 46.45 %) and 68.41 % Zebra (cap 29.85 %).
  - Units: percent of items, two seeds pooled, 930 MATH and 546 Zebra items.
  - Paired SEs are in section 3.
  - Source: `experiments/E-0169/results/probes/p5.md`.
- **DB7 in E-0168 p4:** 53.23 / 66.85 (`experiments/E-0168/results/probes/p4.md`).
- **Published GGA+PW rule (G7):**
  - E-0169: 26.99 / 19.78.
  - E-0168: 25.43 / 29.12.
  - DB7 beats G7 by +27.80 ± 1.25 MATH and +37.73 ± 1.70 Zebra (E-0168 post-hoc).
- **STEP+PW and PACE-4/8** sit 7–20 points below the Eq. 8 DP. Source: `process/readings/E-0156-p3/reading.md`.
  - At 5.79 bits: STEP+PW −12.50 / −19.58, GGA+PW −1.46 / −3.54.
  - At 6.44 bits: PACE −10.00 / −7.29.
- **KV:** uniform K3 (KIVI g128). PM-KVQ appears only as a named baseline and has not been run (`CHARTER.md`).

## 3. Deficit
The reference is the best plan we hold. I take "our method" to mean any new model's picks. Whether HX1017 counts as ours is unclear (see below).

| Contrast (E-0169 p5, paired, item-clustered) | MATH | Zebra |
|---|---|---|
| DB7 − HX1017 | −14.09 ± 1.13 pp; 52.15 vs 66.24 | −9.80 ± 1.37 pp; 68.41 vs 78.21 |
| Simultaneous 95 % | [−16.99, −11.18] | [−13.32, −6.28] |

Source: `experiments/E-0169/results/probes/p5.md`.

- **What the reference has that we may not use.**
  - HX1017 is DB7 with two heads exchanged: layer 17, head 16 from 3 to 2 bits, and head 27 from 2 to 3 bits (`E-0165-p2/reading.md`).
  - The goal card lists the "K4 kept response and first-power width price" as dropped, and calls HX1017 "in hand, not ours yet".
  - I did not verify how HX1017 was chosen, so whether it is usable is `unknown`.
  - HX1017 was chosen by an empty-history control selector, not by a model (p5.md).
  - The quad plan comes from E-0170 (below). Its dither schedule was set after a replay screen on the same development manifests.
- **Gain shown at equal budget:**
  - HX1017 over DB7: +14.09 ± 1.13 MATH and +9.80 ± 1.37 Zebra (p5.md).
  - DB7+quad (subtractive quad dither, 2-bit state codec) over DB7, fixed allocation (`process/readings/E-0170-fin/reading.md`):
    - MATH +16.29 pp (SE 1.15, CI [14.03, 18.49]).
    - Zebra +2.29 pp (SE 1.61, CI [−0.82, 5.50]).
  - State bytes are 6,998,272 for both, plus 100 B per row of bookkeeping outside the arrays.
  - The extra 768 bits over the planner cap were not reconciled.
  - Quad costs more state-kernel time (29.6 vs 21.0 ms per step). Engine windows ran 2,768 vs 3,648 tok/s (noisy).
- **HX1017 vs quad:** the difference is +2.20 pp MATH and −7.51 pp Zebra for quad against HX1017. The reading gives no paired SE for it.
- **Oracle gain:** none computed. The restore oracle is proposed only, "needs no GPU work".
- **Known ceiling:**
  - Fixing every remaining quad cap gives at most +28.71 pp MATH and +17.49 pp Zebra.
  - Fixing only finished errors gives at most +2.85 pp MATH and +11.81 pp Zebra.
  - Source: `E-0170-fin/reading.md`.
  - Finished-item accuracy is the same for all non-G7 plans (96.7–97.4 % MATH, 97.5–97.9 % Zebra), so every DB7-vs-HX1017 difference is cap share (p5.md).
  - Nothing there excludes a useful gain.

## 4. Raw cases
- **Draw rule.** From `experiments/E-0169/results/p5/pairs12_169.txt`, keep the pairs where DB7 (A1) failed and HX1017 (A1c) was right. The file's rule for choosing its 12 is not stated in it.
- **Count.** Only 2 of the 12 qualify: `mathtrain|algebra|1026` and `mathtrain|algebra|1083`. The file's other pairs are A1 right / A1c wrong, or involve the SHAM control.
- **Signals.** The file records only the capped flag and the character count. No per-token signals are recorded there; the unit-level costs are `unknown`.
- **Full path:** `/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0169/results/p5/pairs12_169.txt`.

| id | Input | DB7 output | HX1017 output |
|---|---|---|---|
| algebra\|1026 (gold 10/7) | Ball height y = −4.9t² + 3.5t + 5, find the time it hits the ground | Capped, 33,230 chars; ends in re-checks ("One more check on the arithmetic…") | Finished, 16,557 chars; ends `\boxed{\frac{10}{7}}` |
| algebra\|1083 (gold 2.33) | y = −6t² − 10t + 56, time to hit the ground, to the nearest hundredth | Capped, 35,730 chars; keeps re-checking after reaching t = 7/3 | Finished, 25,950 chars; ends `\boxed{2.33}` |

## 5. Where the loss sits
- **Cap share vs answer quality.** Almost all of the DB7-vs-HX1017 gap is cap share.
  - MATH cap: 46.45 % vs 31.67 %. Zebra cap: 29.85 % vs 20.15 %. Source: p5.md.
- **Accuracy among finished items.** About 97 % for all non-G7 plans, so the flat result is the finished-answer accuracy.
- **MATH length bins, HX1017 vs DB7 accuracy:**
  - 2–4K: 91.9 vs 80.5.
  - 4–8K: 71.9 vs 56.9.
  - 8–12K: 43.2 vs 29.1.
  - 12–16K: 21.3 vs 12.8.
- **Zebra grids:**
  - HX1017 wins at 3×3 (93.8 vs 82.5), 4×2, 4×3, 5×2 (73.8 vs 46.2) and 6×2.
  - It is slightly lower at 2×3 and 2×4 (95.0 vs 97.5, small cells).
  - Full tables are in `results/p5/analysis169.json` (`by_bin`, `by_grid`).
- **Quad dither, share of finished answers that are wrong (E-0170-fin):**
  - Zebra finished accuracy: 97.52 / 85.68 / 81.90 % for DB7 / quad / iid.
  - The unconditional finished-wrong share rises by 10.07 pp under quad on Zebra, offsetting about 81 % of its completion gain.
  - On MATH it rises by 1.45 pp.
- **Part of the system:**
  - Replay state-error reduction by quad is 23.8 / 29.2 % at writes 255 / 511, and rises 0.7 / 5 % at write 63.
  - Without the 20 worst heads the reduction is 10–14 %.
- **RULER:** all arms are 91.2–91.3 in E-0168 p4 (flat). It is not measured in E-0169 or E-0170.
- **Seeds:** E-0168 post-hoc seed splits are consistent with the pooled signs.

## 6. Failed attempts on this deficit

| Attempt | Score | Source |
|---|---|---|
| E-0168: growth-bounded A1 drift rule | MATH 51.29 (−1.94 ± 0.98 vs DB7); Zebra 65.48 (−1.37 ± 1.22) | E-0168 p4.md |
| E-0168: whole-plan replay B1 | 54.62 / 68.59 (+1.40 ± 1.01 / +1.74 ± 1.19 vs DB7, no resolved gain) | E-0168 p4.md |
| E-0168: A1sham control | 55.75 / 67.77 | E-0168 p4.md |
| E-0169 A1 (conditional exit selector) | Chose DB7, so A1−DB7 = 0 by construction. A.md forecast 55.3 ± 3 MATH vs 52.15 observed, outside the band. `advance=false`, `control_wins=true`. | E-0169 p5.md |
| E-0169 rank-1 carry | Failed its frozen gate (44.6 % < 50 %); B1 dropped by the gate | E-0169 p1 |
| E-0156: STEP and PACE | See section 2 | E-0156-p3 reading |
| E-0155: whole-plan replay ordering | Stopped at its stop rule | E-0155 p1 |

- **Never explained:**
  - HX1017 beats DB7 by 14 pp and 10 pp, but its own whole-plan replay showed no improvement (−31e-6 [−70e-6, +7e-6]) (E-0165-p2 reading).
  - DB7+quad beats DB7 by +16.29 pp, against a forecast of 1–5 pp (E-0170-fin).
  - Pairwise ordering error of frozen forecasts stays near chance:
    - E-0169: Eq. 8 0.633 MATH and 0.500 Zebra; A.md 0.300 and 0.433.
    - E-0168: 0.4 MATH (8 resolved pairs) and 0.3 Zebra (5 resolved).
  - The ordering gain over Eq. 8 matches the rival orders on resolved pairs.

## 7. Papers
- `frontier.md` has one row I read in full:
  - **Window-corrected Fisher** (arXiv:2612.12939): state pruning with a 4-bit GGA side test. It minimises Σ_h c(τ_h/2, W) R_h(d_h), with c(λ,W) = [1 − (λ/W)(1 − e^{−W/λ})]^{-1} and τ_h = 1/(1 − ᾱ_h), from 2K-token gradient calibration.
    - Reported gain: retrieval 38.88 vs Fisher 33.80, on GDN-1.3B at 30 % kept.
    - It assumes cross terms are negligible, and §5 says quantization hurts more than the model predicts.
    - It is a recent alternative, and it appears in the records as the user's G-74 target.
- **The two strongest applicable methods** are GGA+PW (Eq. 8) and the STEP/PACE state allocators, which are in the records as the published comparators. Their equations and reported gains are `unknown` from what I opened; I did not open their paper rows.
- **KV side:** `frontier.md` lists HqeKV, KVmix, RDKV, AATC and Block-GTQ. None of them has been validated on generated-answer accuracy on this hybrid.

## 8. Frozen before anyone invents
- **Smallest useful gain:** 2.5 pp per task, from the E-0170 fin brief ("+2.5 pp margin" in `E-0170-fin/reading.md`). E-0168/E-0169 used a ≥ 4 pp gain over the sham (`gain_ge_4pp_vs_SHAM`).
- **Development units.** MATH 930 and ZebraLogic 546 items, two seeds each (the E-0169 p3 manifests). These have been read repeatedly: E-0168, E-0169 and E-0170 all scored them, so they are development units.
- **Reserved units.** The plan step asks for unused A0-screened MATH items and fresh ZebraLogic puzzles. Their counts are `unknown` here, and nobody has read them.
- **Paired SE reachable.** With 930 MATH and 546 Zebra items at two seeds, paired SEs have run 1.0–1.3 pp (MATH) and 1.2–1.8 pp (Zebra). Only contrasts of about 3.5+ pp are resolvable at simultaneous 95 % (critical value 2.576 as locked).
- **Budget.** Scoring cost is about 0.00088 GPU-h per generation (E-0168 p4). That is ≈ 2.6 GPU-h per plan on 930 + 546 items × 2 seeds. Per-experiment cap 64 GPU-h; E-0170 scoring was about 7.5 GPU-h.

```evidence
deficit: "DB7 52.15 % MATH / 68.41 % Zebra vs HX1017 66.24 / 78.21, −14.09 ± 1.13 MATH and −9.80 ± 1.37 Zebra, experiments/E-0169/results/probes/p5.md"
equal_budget_gain: "DB7+quad over DB7 +16.29 pp MATH (SE 1.15), +2.29 pp Zebra (SE 1.61) at 6,998,272 B, process/readings/E-0170-fin/reading.md; HX1017 over DB7 +14.09 / +9.80, E-0169 p5.md"
margin: "2.5 pp per task (E-0170 fin brief); E-0168/E-0169 used ≥ 4 pp over the sham"
units: "930 MATH + 546 ZebraLogic items, two seeds, the E-0169 p3 manifests; already read in E-0168, E-0169 and E-0170"
reserved: "unknown: unused A0-screened MATH items and fresh ZebraLogic puzzles per the plan step; counts not in the records I opened"
budget: "about 0.00088 GPU-h per generation (E-0168 p4), about 2.6 GPU-h per plan; 64 GPU-h per experiment; paired SE 1.0–1.8 pp"
ceiling: "none known as an excluding bound; upper limits of +28.71 pp MATH and +17.49 pp Zebra from fixing every quad cap (E-0170-fin reading); finished-item accuracy is ~97 %, so the loss is cap share"
```
