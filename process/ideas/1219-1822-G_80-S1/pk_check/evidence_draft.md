# Evidence sheet for G-80 S1 (idea cycle 1219-1822)

I read files under `/login2-data/leesangjun/SJ/actquant/rloop` (the root). No `evidence_draft.md` exists, so this is a fresh sheet. I did not open `RESEARCH.md`, `decisions.jsonl`, `process/memory.md`, `process/findings.md` or the `*.pi.md` / `*.draft.md` plans. Bash was disabled, so I read the records and grepped the JSON by hand. Where a number comes from a probe's own text and I did not re-derive it, the file is named.

## 1. Goal

**User's words** (`process/ideas/1219-1822-G_80-S1/pk_evidence/user_words.md`):
- G-80, 12-18: "단기적으로는 state 및 KV mixed precision 이 각각에서 기존 최신 최선 연구보다 좋은 모델링을 얻는 거임"
- G-81, 12-18: "그 단기적인 목표로 state mixed precision 모델링이 기존 최신 최선 연구보다 더 좋게 나오는 거고". The state model comes first and KV second.
- G-94, 12-19: "왜 모델링안하냐고". The user wants the modelling itself, not more engine checks.
- G-85, 12-18: "아니 모델링을 했으면 예측이 잘되는지를 확인을 해야지". Every model must be prediction-checked.
- G-87 / G-89: the score is free, but accuracy only judges. It does not define, calibrate or train the cost.
- G-90, 12-18: the modelling may come from any applicable research field, not only quantization.

**Plan step** (`goal.md`):
- One trial on Qwen3.5-4B AWQ W4, K3 g128 KV, PW-S8 state, the real 128-token cache path and a bf16 teacher.
- Arms: the published two-stage G7 first, then DB7 and both remedies at the same state cap.
- Items: E-0162 set A, 930 MATH × 2 and 546 ZebraLogic × 2 after freshness checks, plus retrieval.
- Score: pairwise ordering errors and simultaneous item-clustered 95 % accuracy contrasts. Report the A0-stopped MATH selection and the easy-grid Zebra mix.
- Excluded: equivalents of live C_w, fitted width laws, and verdict-dependent designs.

**Final score, budget and constraints:**
- The charter's success test (§7) is a frozen procedure whose locked picks beat both knapsack and grid. That is the Transformer-era wording. The hybrid deliverable D1 (§1.1) asks for a paired accuracy win at equal measured runtime memory over the best static cell and over KIVI g128, GGA+PW and PM-KVQ.
- Compute: at most 64 GPU-h per experiment, and anything larger needs PI approval (`CHARTER.md` §5, §9). The directives set 1500 GPU-h in total (D-151).
- D3 asks for a packed engine at ≥ 6,000 tok/s per RTX PRO 6000 with codec-oracle parity.
- D-151: no stride 1, no 2-bit-base costs, no head groups, no eviction or cap. Generation is never shortened. MATH and ZebraLogic run with a 16,384 cap.
- D-152: every model, Eq. 8 included, is prediction-checked on held-out plans with forecasts frozen first. No PI-alone decisions.

## 2. Strongest existing method here

**Published GGA + PW-S8 (two-stage DP with fp16 pivots, "G7" at 7 MB).**
- It was run faithfully. The codec is bit-equal to the repository's, and the packed engine has RC=0 against a frozen reference (`experiments/E-0163/report.md`, `experiments/E-0164/report.md`).
- At 7 MB, GGA+PW (G) against our Eq. 8 per-head DP (A = DB7), fresh MATH items, 120 items × 2 seeds, bf16 KV, 16,384 cap (`experiments/E-0136/report.md`, p3, table at lines 16–23):

| Task | A (DP) | G (GGA+PW) | A − G (± paired item SE) |
|---|---|---|---|
| MATH | 40.4 | 24.2 | +16.2 ± 2.9 |
| ZebraLogic (7 MB) | 3.3 | 0.0 | +3.3 ± 1.4 |

- Earlier items gave +18.3 ± 3.4 (E-0136 p2, line 81).
- At 5.79 bits on the E-0156 items, GGA+PW minus DP is −1.46 pp (SE 2.08) on MATH and −3.54 pp (1.55) on ZebraLogic (`process/readings/E-0156-p3/reading.md`). At 6.44 bits it is +2.08 (1.55) and +2.92 (1.41).
- G7 on the E-0156 items at 4.45 bits (7 MB): not run. The reading says "GGA+PW … absent at this rate on these items".
- Our DP (DB7) is stronger than the published rule at 7 MB, so the real bar for any remedy is DB7.
- PACE-4/8 (6.44 bits) scores 10.00 pp (SE 1.88) below DP on MATH and 7.29 pp (2.05) below on ZebraLogic. STEP+PW at 5.79 bits is 12.50 pp (2.34) and 19.58 pp (2.48) below DP. Both ran on our engine with the deviations listed in the reading.

## 3. Deficit

**Against the fp32-state reference** (same W4, same K3 KV, fp32 recurrent state), 480 generations per task and arm. From `process/readings/E-0156-p3/reading.md`:

| Rate | fp32 minus DP, MATH (pp, SE) | fp32 minus DP, ZebraLogic (pp, SE) |
|---|---|---|
| 5.79 bits | +1.25 (1.86) | +1.25 (1.38) |
| 6.44 bits | +1.04 (1.67) | +1.88 (1.50) |
| 4.45 bits (7 MB) | +30.62 (3.26) | +67.08 (3.08) |

- At 4.45 bits the numbers are DB7 44.58 % against fp32 75.21 % on MATH, and 22.92 % against 90.00 % on ZebraLogic.
- Only the 4.45-bit gap is established. At 5.79 and 6.44 bits DP and fp32 are not separated.
- The ZebraLogic items are the easier grids: 3×5, 5×3, 3×6 and 6×3 only. No unused 4–6 grids were left (`experiments/E-0156/report.md`).
- **What the reference has that we may not use.** It has an fp32 state, about 4× the bits (4.45 against 32 bits per value), and no byte cap. The bf16 teacher is also not a deployable arm. The fp32 arm keeps W4 and K3, so it is not the original unmodified model (reading, `does_not_show`).

**The complete-plan ordering gap**, which is the plan step's question. The 21 locked 7 MB plans give 210 pairs on 480 common cells (`experiments/E-0153/results/probes/p4.md`):

| Score | Spearman with accuracy differences | Note |
|---|---|---|
| Eq. 8 2K (published GGA cost) | 0.638 [0.436, 0.795] | the bar |
| live readout C_w | 0.681 [0.474, 0.816] | paired difference to Eq. 8: +0.043 [−0.070, +0.126] |
| whole-plan replay (distance, K3-on) | 0.715 [0.536, 0.895] | paired difference to Eq. 8: +0.077 [−0.146, +0.357]; undecided by the rule (`experiments/E-0155/results/probes/p2.md`) |

- Eq. 8 reaches 0.762 sign agreement over all pairs and 0.835 on the 109 pairs with an accuracy gap of 10 points or more.
- Eq. 8's per-pair rank is the same in the wrong places on the 10 plans not built from Eq. 8: 0.684 on those 45 pairs.
- Per-head isolated gains do not carry to the complete plan. Eq. 8 is wrong on 9 of the 12 large misorders listed in section 4.

**Gain shown at equal budget:**
- DP over the published two-stage rule at 7 MB: +16.2 ± 2.9 MATH (E-0136 p3).
- DP over GGA+PW at 5.79 and 6.44 bits: none established.
- STEP price and PACE price at a given rate: negative, as in section 2.
- Whole-plan replay as a plan selector: no accuracy contest has been run.
- Hindsight (oracle) gain: none on accuracy. The one oracle in the records is E-0158's "Y": scales fitted on an fp32 shadow state, not deployable. It removes 99.4 % of the log-norm growth of head 22/16, but it is worse elsewhere (direction error 0.71 against 0.41, output JSD 0.029 against 0.011), so its accuracy effect is not shown.

**Known ceilings:**
- At 5.79 and 6.44 bits there is no room: fp32 is +1.04 to +1.88 pp above DP, with SE 1.4–1.9. The reading says this "establishes neither equivalence nor a hard accuracy ceiling".
- For ordering, a perfect single score per plan reaches Spearman 0.989 (extrapolated) or 0.956 (held out), so the room above Eq. 8 is 0.32–0.35. The detectable gain on common cells is +0.27 (E-0153 p4). On the 45 pairs without Eq. 8-built plans, even a perfect score is detected only 0.77 of the time. That subset can only refute.
- Replay's own split-half reliability is 0.993, but its Spearman with accuracy is 0.714 in each half. The residual gap is therefore not trace noise in the score (E-0155 p2).

## 4. Raw cases

**Rule.** Take the 12 plan pairs where live C_w gets the sign wrong against accuracy with |accuracy gap| ≥ 10 points. The list is the one E-0154 fixed before reading accuracy (`experiments/E-0154/results/probes/p2.md`). Keep the pairs where Eq. 8 2K is also wrong and whole-plan replay (K3-on distance) is right. That is 9 of the 12, so all that exist are shown.

**What the cases lack.** These are teacher-forced plan pairs, so no generated outputs exist for them. The "two outputs" are the plan-level accuracies. The only stored text is the cap-hit rows in E-0153 p5 (`experiments/E-0153/results/probes/p5.md`).

**Sign convention.** Differences are cost(B) − cost(A). A positive value means A is predicted more accurate. d is the accuracy of A minus B in points on the common cells. "Right" means the sign matches d.

Plan accuracy on its own cells (E-0154 p1 table): P73HX0 32.5, P73HX1017 55.8, P69HG7 53.4, P138B 37.9, P69H7 37.0, P50D7 41.8, P54DGC7 27.7, P56GC7 16.7.

| # | A vs B | Input | d (pts) | Eq. 8 2K diff | C_w diff | Replay distance diff |
|---|---|---|---|---|---|---|
| 1 | P73HX0 / P73HX1017 | same 7 MB state bytes, K3, 480 cells | −23.3 | +0.143 (wrong) | +0.377 (wrong) | −6.8e-4 (right) |
| 2 | P69HG7 / P73HX0 | same | +21.0 | −1.119 (wrong) | −0.481 (wrong) | +1.28e-3 (right) |
| 3 | P73HX1017 / P138B | same | +17.9 | −3.391 (wrong) | −0.347 (wrong) | +6.1e-4 (right) |
| 4 | P69H7 / P73HX1017 | same | −17.9 | +0.165 (wrong) | +0.872 (wrong) | −1.33e-3 (right) |
| 5 | P69HG7 / P138B | same | +15.6 | −4.367 (wrong) | −0.451 (wrong) | +1.21e-3 (right) |
| 6 | P69H7 / P69HG7 | same | −15.6 | +1.141 (wrong) | +0.977 (wrong) | −1.92e-3 (right) |
| 7 | P50D7 / P73HX1017 | same | −15.2 | +3.376 (wrong) | +0.537 (wrong) | −4.6e-4 (right) |
| 9 | P50D7 / P69HG7 | same | −12.9 | +4.351 (wrong) | +0.642 (wrong) | −1.06e-3 (right) |
| 12 | P54DGC7 / P56GC7 | same | +11.0 | −13.024 (wrong) | −3.151 (wrong) | +7.30e-3 (right) |

**The three excluded pairs:**
- P138A / P73HX0 (+14.2): Eq. 8 right.
- P56GC7 / P138C (−11.2): Eq. 8 right.
- P52DGB7 / P73HX0 (+11.0): replay wrong and Eq. 8 right.

**Where the pairs part.** Plans P73HX1017 and P69HG7, which have few 2-bit heads (421 and 387, against 431–659 for most others), are the better ones. Eq. 8 favours the other plan in 8 of the 9 pairs, and its error can be large (−13.0 in pair 12).

**Other recorded signals:**
- In C_w, two fixed token positions per stream carry 82–85 % of |D|. They flip the sign in only 2 of the 12 wrong pairs, against 3 of 97 right pairs (`experiments/E-0154/results/probes/p2.md`).
- Cap hits (E-0153 p5): of the capped-row gap in the worse plan, 48.2 % [32.3, 61.6] consists of rows that state the right answer and do not stop. A strict boxed-answer detector gives only 7.2 %.

**Paths:**
- `experiments/E-0155/results/p2_scored.json` (misorders block, lines 123–470)
- `experiments/E-0154/results/p1_breakdown.json`
- `experiments/E-0154/results/p2_result.json`
- `experiments/E-0153/results/p4_rule.json`

## 5. Where the loss sits

- **By task:** at 4.45 bits the MATH gap is 30.62 pp and the ZebraLogic gap is 67.08 pp. At 5.79 and 6.44 bits both are flat, within +1.0 to +1.9 pp (E-0156 p3 reading).
- **By rate:** large loss only at 4.45 bits (7 MB). It is flat from 5.79 bits up. DP against G at 12 MB is +2.2 ± 1.8 (E-0136 p3). At 6 MB every allocation collapses to about 12 %.
- **By output length:** DP's gain over G sits almost entirely in capped items. At 7 MB MATH, items under 4K and 4–8K both reach 100 % for both arms, while the 100 capped items score A 28.5 against G 9.0 (+19.5 ± 3.4) (E-0136 p3, line 27).
- **Cap-hit accounting:** at 4.45 bits cap-hit rates are 54.8 % / 73.3 % for DB7 (MATH / ZebraLogic), 88.3 % / 99.8 % for the STEP price, and 87.9 % / 100 % for the PACE price. Since A = 1 − H − F, extra cap-hit mass accounts arithmetically for the whole net loss, with the wrong-uncapped share almost unchanged. E-0138 had the same pattern: "completed-wrong rate unchanged".
- **By pair gap size** (sign agreement, C_w / Eq. 8 2K, E-0154): gap 0–2 pts 0.57 / 0.62; 2–6 pts 0.56 / 0.69; 6–15 pts 0.78 / 0.79; 15+ pts 0.90 / 0.82. Replay on all pairs is 0.857.
- **By pair type** (Spearman, C_w / Eq. 8 2K): both plans Eq. 8-built (55 pairs) 0.618 / 0.652; one built (110 pairs) 0.683 / 0.574; neither built (45 pairs) 0.628 / 0.684.
- **By layer group** (share of C_w over layers 0–5 / 6–11 / 12–17 / 18–23): 60 / 15 / 11 / 14 %. Unweighted cost gives 2 / 8 / 14 / 76 %.
- **By stream** (Spearman, C_w): 0.651 / 0.726 / 0.683 / 0.586. Stream reliability is 0.927 (Spearman–Brown).
- **By head (state-norm drift):** only 5 of 768 heads (layer 22 heads 12, 16 and 17; layer 19 heads 14 and 15) have a norm ratio above 2. Layer 22 head 16 reaches 4.7e8. The drift is a property of the head and width: D correlates 0.98–0.99 across plans (E-0157, E-0158). Head 22/16 stays at width 2 under the first-power price (E-0167).
- **By component (flat results):**
  - K3-on and K3-off replay give nearly the same Spearman (0.715 and 0.713), with plan-level 0.997 between them.
  - The number of 2-bit heads has Spearman −0.057 with accuracy.
  - The K3-priced and clean Eq. 8 widths differ on only 4.2 % / 3.3 % of heads (E-0144 p1).
  - Pair-specific and common-cell differences agree at 0.999.

## 6. Failed attempts on this deficit

| Change | Result | File |
|---|---|---|
| Eq. 8 × window correction (arXiv:2612.12939), "B", against DB7 at 6,998,368 B, fresh MATH seeds 6–9 | 37.92 against DB7 46.67 (−8.75, SE 2.04) | `experiments/E-0138/report.md` |
| Eq. 8 on 24 non-benchmark 16K traces, "C", same setting | 27.92 against 46.67 (−18.75, SE 2.62); loss is more cap hits | same |
| STEP price DP at 4.45 bits | −32.92 / −22.92 pp against P52DB7 (MATH / ZebraLogic) | E-0156 p3 reading |
| PACE price DP at 4.45 bits | −32.71 / −22.92 pp against P52DB7 | same |
| PACE-4/8 at 6.44 bits | −10.00 / −7.29 pp against DP | same |
| Live C_w (token-local gradient) | Spearman 0.681 against 0.638; undecided | `experiments/E-0154/results/probes/p1.md` |
| Whole-plan replay | 0.715; undecided | `experiments/E-0155/results/probes/p2.md` |
| K3-priced Eq. 8 | +0.045 [+0.005, +0.109] on one draw, −0.005 on the other; mixed | `experiments/E-0144/results/probes/p2.md` |
| Kept-response price C_h (K4 stage A) | −0.09 [−0.12, −0.04] with Eq. 8; HX1017 unresolved against C_w; K4 retired as stated | `experiments/E-0165/report.md` |
| First-power width price | not licensed by E-0166 (own error falls near the square law); changes 144 heads at 7 MB; no accuracy | `experiments/E-0166/report.md`, `experiments/E-0167/report.md` |
| Screened-drift DB7 plan | 36 heads changed; its accuracy contest was never run | `experiments/E-0157/report.md` |

**Never explained:**
- The 12 large misorders. Concentration on a few tokens is rejected, and the cause stays open (E-0154 p2).
- The 12 MB gain of +5.8 ± 2.1, which JSD does not explain (E-0136 p2, line 98).
- The size of the 7 MB cap-hit excess. The fp32 stop-mass step was never run, and stop misses are 48.2 % of the cap gap but "not a cause" (E-0153 p5).
- Why the oracle Y is worse elsewhere (E-0158).
- No accuracy result exists for any plan chosen by C_w or by replay.

## 7. Papers

Frontier refreshed 2026-12-18 (`process/frontier.md`). Equations are from fetched summaries, so check them against the PDFs before using one in a proof.

1. **GGA + PW-S8 (arXiv:2610.39931).**
   - It decides per-head state widths by a two-stage global DP with fp16 pivots.
   - Objective: C(u,b) = (2N_u)⁻¹ Σ_t ‖G^wb(u,t) ⊙ ΔS^(b)(u,t)‖²_F (Eq. 8), where the adjoint G^wb(u,t−1) = Aᵀ J with J = q gᵀ + G^wb. It sums diagonal single-write costs along the reference trajectory.
   - Reported gain: Qwen3.5-4B seven-task macro 69.83 % against 63.67 % for STEP@4+PW-S8, at 5.784 against 5.790 bits per value including the window. On 9B it is 78.63 against 70.02. It uses 32 × 2,048 calibration tokens.
   - Limit: no cross-write terms and no finite-precision rounding feedback.
2. **PACE (arXiv:2610.29545).**
   - It decides which heads are held at 8 bits (a quarter) and rounds the state every d_P = 8 tokens, with an INT8 write buffer.
   - Objective: retained error E_h ≈ e_h / (1 − a_h^{2dP}).
   - Reported gain: Qwen3.5-4B at 6.44 bits, 62.6 against DAMP INT4's 58.2 on MATH-500. On 9B RULER-32K it is 98.7 against 93.3. Thinking is disabled and decode is capped at 1,024 tokens.
   - Limit: its bound uses decay only, not delta-rule erase or readout.
3. **Recent alternative: the window-corrected Fisher / Eq. 8 pruning cost (arXiv:2612.12939, 2026-12).**
   - It decides per-head state truncation by minimising Σ_h c(τ_h/2, W) R_h(d_h) with c(λ, W) = [1 − (λ/W)(1 − e^{−W/λ})]⁻¹, using 2K calibration tokens with gradients.
   - Reported gain: GDN-1.3B at 30 % kept, retrieval 38.88 against 33.80 for plain Fisher.
   - Its quantization side test lost to DB7 here, as "B" in section 6.
   - Other recent rows in the frontier file are STEPQuant (arXiv:2609.38169), LoReS (arXiv:2611.01864) and the observability-Gramian allocation (arXiv:2609.30950).

## 8. Frozen before anyone invents

These are the values the records and plan fix. I did not choose any of them.

- **Smallest useful gain.**
  - MATH: +4 points for a − b (a, b are the two remedies) and +3 over P73HX1017, from E-0162's power design. The reading's "narrower" note says the gate is accuracy, not Spearman.
  - Ordering: Spearman ≥ 0.91 on the 210 common-cell pairs (confirm), and ≤ 0.64 means refuted. The detectable gain is +0.27 (E-0153 p4, `experiments/E-0153/results/p4_rule.json`).
  - Reason: below +4 the contest has under 0.8 power.
- **Development units of the trial.**
  - MATH: 930 items × 2 seeds from E-0162 set A (1,104 = 1,078 length-screen only + 26 ledger only).
  - ZebraLogic: 546 items × 2 seeds from set A (506 untouched + 40 length-screen only). Room above DB7 is known only for the 3×5, 3×6, 5×3 and 6×3 grids.
  - Arms: G7, DB7 and the two remedies.
  - The A0-stopped MATH selection and the easy-grid Zebra mix are reported (`experiments/E-0162/report.md`).
- **Units reserved for later confirmation.**
  - MATH: the 174 items of set A not used by the 930, on a count of 1,104 − 930.
  - MATH: the 210 "scored-only" items (set B) are ambiguous. E-0162 says the files do not settle whether the E-0132 p26 items chose plans, and those 210 are 9.6 % of the pool.
  - Ambiguous pool: 2,801 pool items were never screened.
  - ZebraLogic: all of set A (546) is used by the trial. Set B's 454 extra puzzles were already scored in earlier verdicts.
  - Nobody has read the units reserved from set A. I could not verify that from files, because no lock lists them.
- **Budget.** The per-experiment cap is 64 GPU-h, and the proposed designs cost far less (E-0162):
  - MATH 930 × 2 for four arms: 9.9 GPU-h.
  - ZebraLogic 120 × 8: 7.5 GPU-h.
  - ZebraLogic 546 × 4: 30.0 GPU-h; 546 × 2 is not tabulated, and half of that (about 15) is only my scaling.
  - RULER-hard: 0.55 GPU-h (scaled, not measured).
  - Serving speed is the other limit. E-0164 smoke measured 3,069–3,482 tok/s (STEP / GGA / DP, RC=0), below the 6,000 bar. E-0159 measured 5,912–6,549 tok/s on the other engine build.
- **Paired SE it can reach** (E-0162, four arms, z = 2.394, proxy variances):

| Contrast | Half-width (pp) | SE (half-width / 2.394) |
|---|---|---|
| a − b | 2.92 | 1.22 |
| a − DB7 | 2.58 | 1.08 |
| a − rule (GGA+PW) | 2.64 | 1.10 |

  - Power for a − b = +4 is 0.81 on MATH.
  - Zebra at 120 × 8: half-width 5.0 and minimum detectable a − b of 6.76 points.
  - These use proxy variances. Zebra variance comes from 15–18-cell puzzles, so the Zebra numbers are assumptions for other grids.

```evidence
deficit: "DB7 44.58 % vs fp32-state 75.21 % MATH and 22.92 % vs 90.00 % ZebraLogic at 4.45 bits (7 MB): −30.62 ± 3.26 and −67.08 ± 3.08 pp; flat (+1.0 to +1.9, SE 1.4–1.9) at 5.79 and 6.44 bits; G7 vs fp32 at 7 MB not run; process/readings/E-0156-p3/reading.md"
equal_budget_gain: "DB7 over published GGA+PW at 7 MB, MATH +16.2 ± 2.9 and ZebraLogic +3.3 ± 1.4 (E-0136 p3; +18.3 ± 3.4 on earlier items), experiments/E-0136/report.md; none established at 5.79 or 6.44 bits"
margin: "+4 pp MATH (remedy a vs b), +3 over P73HX1017; ordering Spearman ≥ 0.91 on 210 pairs (≤ 0.64 refuted), against Eq. 8 2K 0.638, live C_w 0.681, replay 0.715; experiments/E-0162/results/probes/p1.md, experiments/E-0153/results/probes/p4.md"
units: "MATH 930 items × 2 seeds and ZebraLogic 546 items × 2 seeds (E-0162 set A), arms G7, DB7 and two remedies at one state cap; MATH A-set is 0-fresh only after A0 screen, Zebra mix is easy grids only"
reserved: "MATH set A remainder 174 items (1,104 − 930), plus the ambiguous 210 scored-only items (set B) and 2,801 never-screened pool items; ZebraLogic set A fully used; whether anyone has read the reserved MATH items is unknown from files (experiments/E-0162/report.md)"
budget: "≤ 64 GPU-h per experiment; four-arm design about 9.9 (MATH 930 × 2) + 7.5 (Zebra 120 × 8) + 0.55 (RULER-hard) GPU-h; Zebra 546 × 2 about 15 GPU-h (my scaling of 30.0 for 546 × 4); paired SE about 1.1–1.2 pp MATH (proxy variances); engine serving 3,069–3,482 tok/s vs 6,000 required"
ceiling: "At 5.79 and 6.44 bits fp32 is only +1.0 to +1.9 pp above DP, so no accuracy room (not a proven bound); perfect-score ordering ceiling Spearman 0.989 extrapolated or 0.956 held out, room 0.32–0.35 above Eq. 8 2K, and only refutation is possible on the 45 pairs without Eq. 8-built plans (experiments/E-0153/results/probes/p4.md)"
```
