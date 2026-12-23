# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-24 02:31 KST

## Now
- Goal status: NOT MET. GOAL (user 12-24): at a fixed memory, shrink the recurrent state and the KV cache dynamically and optimally as tokens grow. Accept: at equal measured peak memory beat the best static plan that fits at the last token AND KV-only progressive narrowing (PM-KVQ style). Status: NOT MET (KV-only narrowing beats static; no joint result yet).
- ORDER (user 12-24 04:05): first WHY the best state plan (HX1017) is best, solved, with Codex at every step; the dynamic goal after it. Do not close it without telling the user.
- Investigations: E-0194 MAIN (that question; continues E-0192, closed). E-0193 ON HOLD (dynamic goal; r27-r29 end, nothing new). E-0190, E-0191 to close. E-0187, E-0179, E-0180, E-0186, E-0188 waiting.
- E-0194 so far: on MATH the plan beats the FP16 state only by finishing (natural -13.6 [-19.3, -8.0], both forced to close 0.0 [-3.0, 3.0]; 88 items x 3 seeds). 399 heads forget in both DB7 and HX1017, 84 only in DB7; those 84 are slower by themselves (shrink per write 0.032 against 0.115). Hypothesis under test: fast heads may forget, slow ones must remember. Published: faster decay helps finishing (2611.40077), cannot forget cannot stop (2612.29580), decay ranks sensitivity (2608.27513).
- E-0193, no GPU: at 99 MB only 7 MB state + KV 2 bit fits every text (84.2 %, 634 items); KV 3 bit until 12.5K tokens then 2 bit has 84.5 secured and 89.6 if the switch is harmless. At 128 MB static has 89.6 of 90.2: no room pooled. Early FP16 state: ZebraLogic +3.5, MATH -17 (one seed).
- E-0193 STEP 6 (partner has not read it): the loss from narrowing KV 3 -> 2 bit was mostly OUR conversion (rounding twice blows values up about 15 %): right 24.0 -> 35.5 with the scale put right (+11.6 [4.3, 19.1] of 14.9), never narrowed 38.8. Order and K / V results of steps 1 and 3 carry this fault: do not use before a rerun.
- E-0193 STEP 1 RESULT (partner has not read it; 634 items, one seed, bytes computed <= 99 MB, 7 MB state): static KV 2 bit 84.2; KV 3 -> 2 bit when memory is full: all layers at once 87.4 (+3.2 [1.0, 5.4]), one layer at a time from the first layer 89.1 (+4.9 [2.5, 7.4]), from the last 88.3 (+4.1 [1.7, 6.5]); never narrowed 89.9 (over the cap). On the 121 texts still open: order +8.3 [1.8, 15.0], spreading +6.6 [1.1, 12.5]. This is the KV-only rival (PM-KVQ / Downshift idea), not our method.
- Results (E-0192, checked by partner turns): 3-4 bit state writes move the state less than intended (weak update); curing it at fixed widths lifts W5S's closing 30.8 -> 45.0 (+14.2 [9.8, 19.0]), right +10.0 [5.8, 14.4]; explains about 2/3 of the closing gap between HX1017 and W5S. DB7 has another cause (open).
- New (E-0192 step 5b, partner has not read it): exact state + only the old-content loss of HX1017 closes 58.2 vs 43.8 (+14.5 [10.5, 18.8]), right 33.1 vs 20.0 (+13.1 [8.2, 18.2]): FORGETTING SUFFICES by the frozen rule. A more exact state is not always better before the cap.
- Static 7 MB record: RSR 89.6 vs GGA+PW 25.4, exact 92.4; STEP, PACE, LeapQuant not run.
- DB7 (step 6, verdict): its harm sits in its 491 two-bit state heads: those near exact closes 45.8 (exact 43.8), the others near exact 33.5. Step 7: their mean write law alone, without noise, costs 1.8 [-2.8, 6.0] of the 10.2 (OPEN by the rule); the real codec loses 8.5 [4.8, 12.5] more, so most of it is the rounding residual.
- Running: E-0194 r1-r5 (steps 1, 2), then LDo_1, LP0, LP1 by experiments/E-0194/submit.sh, LP1 (r8).
- Review 1224-0345: both directions taken. KV-only narrowing from the first layer is within 0.8 points of never narrowing at 99 MB, so KV order cannot earn the acceptance; the room is the state. A precise (FP16) state gives ZebraLogic +4.8 [2.0, 7.5] right answers ended before 9,728 tokens (all of its +3.5) and costs MATH -11.4 there (-17.0 in all). One seed.
- Step 3a (partner has not read it): answers lost by narrowing, forced to close: MATH 6 of 7 right (not delivered), ZebraLogic 5 of 8.
- HELD (user 12-24: root cause, no loose plan comparisons): joint arms.
- E-0193 step 3 (partner has not read it): at 12.5K tokens narrowing K alone costs 7.4 [1.8, 13.4] of the 14.9 points, V alone 4.1 [-0.8, 8.9]. ZebraLogic: K 8.6, V 0.0, both 17.1; MATH: K 5.9, V 9.8, both 11.8. Writing old text again rises in every damaged arm but is not the cause on ZebraLogic (V: same rise, no loss). Forced to close, never-ending MATH texts are right about 80 %. ZebraLogic: NO reading yet, the 1,500-token answer limit cut answers that were still solving (73 of 74); 'puzzle unsolved' is withdrawn.
- Next: E-0194 score194.py (steps 1-3), then the head property on a held-out plan. After that question: E-0193 order without the conversion fault, carried-state replay, PM-KVQ rival, measured peak.
- Baselines named by the user: PM-KVQ (knowledge/literature/2505.18610.md), BreadthKV (2610.05685.md, evicts); neither run yet at 99 MB; our E-0193 arms are not PM-KVQ.
- Published, not ours: KV narrowing when memory fills (PM-KVQ 2505.18610), across requests with a profiled layer order (Downshift 2612.18060); static KV + state grid (2611.38968); stalled updates (2612.29580).
- Scope: long output only, cap 16,384; no eviction, KV floor 2 bit; Gemini off; records not deleted (HELD).
- Older Now: process/notes/now_before_1224-0235.md.

## Queue (last progress)
- [12-19 18:3x] G-91 better than the gradient: K4 and the width law retired; next = idea cycle 1219-1822-G_80-S1.
- [12-19 00:5x] R: G-90 cost models from any field: 6 gated in two rounds, none gave a design (lup1 known); strategy review 3 done (DEC-1219-b); fpt1 known; ops1 known; E-0155 p2 undecided; next from the joint plan.
- [12-18 23:5x] R: G-80/G-81 KV cost model: note kvft1 (Codex) = no test now: no candidate differs from the strongest full K/V rival with a clear margin (E-0151 already has DEFECT key score wrong, gradient right on K4V2 vs K3V3). Blocker: a new account of finite K/V error during long decoding -> an area of the next G-90 batch.
- [12-17 09:5x] 72 MB joint loss: interaction term (G-56, P68HG).
- [12-17 07:2x, blocked until a D1 method beats the incumbent on dev] method-contest prereg for D1 (PM-KVQ / KIVI / GGA+PW).
- Closed (no adoption): lambda picks, DP static pick, front ladder, late switch, write-merge, compact GDN state, eviction, length-schedule joint, per-layer K/V mixing, stride-1 costs, head JSD DP (p51, p64, p66), state menu {2,3,4}, 2-bit-base measurements (p64-p67).

## Recent
- 12-17 07-13h: p64-p68: head costs from a 2-bit base fail; group JSD joint plan ties; bf16 floor found.

## Facts moved from Now (12-18 21:5x)
- JSD is not the plan score (G-87); its sign against accuracy depends on the harness (E-0153 p1). E-0152: any early change redraws downstream errors.
- Portfolio: last first tests: E-0144 OP-Eq8 (state, retired C-0172), E-0146 (state, retired C-0177), E-0147 (state, closed C-0176); KV: none since E-0137. Facts: fp32 vs 7 MB state +29.9 pt (E-0142); one width exchange moves outputs (TV 0.06) not quality (+-0.0005, E-0147); K3 KV makes state errors ~100x first-order (E-0145).
