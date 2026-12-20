# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-18 23:47 KST (PI on gsai-login-2, gs15 + Slurm; kit 122ec3c)

## Now
- Goal status: G-80 state cost model beats published state methods at equal memory: NOT MET; KV cost model: NOT MET. Best checked: Eq. 8 DP vs native published controls (E-0177): 7 MB vs GGA+PW MATH +22.7 (+39.0 with quad); 9.1 MB vs STEP+PW MATH +14.1, Zebra +4.6; 10.9 MB vs PACE MATH +12.5, Zebra +1.7; all from fewer caps (finished accuracy level). Own cost B2: MATH +6.2 [4.0, 8.4] vs HX1017 but Zebra -61.7 (format loss): not adoptable.
- Investigations: E-0182 (cost truth under quad: 6 frozen equal-byte swaps around HX1017, fresh non-benchmark math + JSON prompts, exit and structure loss; truth run on gs15:1); E-0183 (B2 retention localisation, B1 vs B2c, C5 DP plan vs DB7/HX1017 under quad; review pending); E-0181 (cheap quad kernel R2H: kernel +9 % vs rtn, replay passes; frozen 730 MATH + 546 Zebra x 2 seeds non-inferiority run after prefill fix); E-0179 (costs on the retired 16-plan gate; open only for its checks); E-0180 done (subtractive golden-ratio Weyl diverges: MATH 9.0 vs weyl 68.5 / quad 80.5).
- Running: E-0182 truth (gs15:1); E-0181 frozen rerun (gs15 up to 3 GPUs).
- Next: E-0182 scores -> qualifying cost to DP vs HX1017+quad; E-0183 after review; R2H adoption decision.
- Codec: quad (regenerated subtractive dither, quadratic phase) is ours with a narrow claim (consult 1221-0130-ditherlit); report codec gain separately from cost-model gain.
- Scope (user G-99): long-input deferred; long output (MATH, ZebraLogic, cap 16,384). Gemini disabled (user 12-20). Replies in Korean.
- Ruled out: stride 1 (G-51), 2-bit-base costs (G-57), head groups (G-62), gradient costs as OUR method (DEC-1217-d), KV first (G-81), JSD as required score (G-87), 16-plan pair gate as selection criterion (review 1221-0345 F6), shorter caps (8K sign agreement 0.87).
- Watch --ok: /data-store1 user quota ~98 % (rloop share 48 GB; rest user data; user told).
- Older Now text: process/notes/now_before_1221-0610.md.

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
