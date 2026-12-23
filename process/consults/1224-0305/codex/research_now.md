# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-24 02:31 KST

## Now
- GOAL (user 12-24): at a fixed memory, shrink the recurrent state and the KV cache dynamically and optimally as tokens grow. Accept: at equal measured peak memory beat the best static plan that fits at the last token AND KV-only progressive narrowing (PM-KVQ style). Status: NOT MET (KV-only narrowing beats static; no joint result yet).
- Investigations: E-0193 MAIN (this goal). E-0192 (why low-bit state writes stop texts from closing) finishes its last frozen step, then feeds the costs. E-0190, E-0191 to close. E-0187, E-0179, E-0180, E-0186, E-0188 waiting.
- E-0193, no GPU: at 99 MB only 7 MB state + KV 2 bit fits every text (84.2 %, 634 items); KV 3 bit until 12.5K tokens then 2 bit has 84.5 secured and 89.6 if the switch is harmless. At 128 MB static has 89.6 of 90.2: no room pooled. Early FP16 state: ZebraLogic +3.5, MATH -17 (one seed).
- E-0193 STEP 1 RESULT (partner has not read it; 634 items, one seed, bytes computed <= 99 MB, 7 MB state): static KV 2 bit 84.2; KV 3 -> 2 bit when memory is full: all layers at once 87.4 (+3.2 [1.0, 5.4]), one layer at a time from the first layer 89.1 (+4.9 [2.5, 7.4]), from the last 88.3 (+4.1 [1.7, 6.5]); never narrowed 89.9 (over the cap). On the 121 texts still open: order +8.3 [1.8, 15.0], spreading +6.6 [1.1, 12.5]. This is the KV-only rival (PM-KVQ / Downshift idea), not our method.
- Results (E-0192, checked by partner turns): 3-4 bit state writes move the state less than intended (weak update); curing it at fixed widths lifts W5S's closing 30.8 -> 45.0 (+14.2 [9.8, 19.0]), right +10.0 [5.8, 14.4]; explains about 2/3 of the closing gap between HX1017 and W5S. DB7 has another cause (open).
- New (E-0192 step 5b, partner has not read it): exact state + only the old-content loss of HX1017 closes 58.2 vs 43.8 (+14.5 [10.5, 18.8]), right 33.1 vs 20.0 (+13.1 [8.2, 18.2]): FORGETTING SUFFICES by the frozen rule. A more exact state is not always better before the cap.
- Static 7 MB record: RSR 89.6 vs GGA+PW 25.4, exact 92.4; STEP, PACE, LeapQuant not run.
- DB7 (step 6, verdict): its harm sits in its 491 two-bit state heads: those near exact closes 45.8 (exact 43.8), the others near exact 33.5. Open: mean lost update or fluctuating rounding error (step 7).
- Running: E-0193 r11 (state conversion check); E-0192 step 7.
- Next: joint arms (FP16 state / KV3 to 9.7K tokens, 7 MB state, then KV 2 bit at once and from the first layer; 202 texts) when the conversion check passes; why early layers can go first, as a per-layer cost; PM-KVQ's sensitivity widths in the rival; an engine with measured peak.
- Published, not ours: KV narrowing when memory fills (PM-KVQ 2505.18610), across requests with a profiled layer order (Downshift 2612.18060); static KV + state grid (2611.38968); stalled updates (2612.29580).
- GPUs: `bash experiments/gs14_free.sh` before every Slurm submission (gs14 first).
- Scope: long output only, cap 16,384; no eviction, KV floor 2 bit; Gemini off; gs15 off, Slurm; records not deleted (HELD).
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
