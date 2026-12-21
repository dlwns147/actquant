# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-21 23:50 KST (PI on gsai-login-2, gs14 first + Slurm RTXPro6000; gs15 not used per user 12-21)

## Now
- Goal status: G-80 state cost model beats published state methods at equal memory: NOT MET; KV cost model: NOT MET. Best checked: Eq. 8 DP vs native published controls (E-0177): 7 MB vs GGA+PW MATH +22.7 (+39.0 with quad); 9.1 MB vs STEP+PW MATH +14.1, Zebra +4.6; 10.9 MB vs PACE MATH +12.5, Zebra +1.7. Own cost B2 not adoptable (Zebra format loss).
- Investigations: E-0185 (root cause of state-error damage: future-read subspace; circularity cross-scoring test frozen, gs14); E-0186 (read-subspace mechanism in non-GDN state models: pilot SUPPORTED for Qwen GDN 7 b X/F 0.88 and Nemotron Mamba-2 10 b X/F 0.86, n=4 each, simplified harness; causal past-read basis V/F 0.89 Mamba-2 vs 0.54 GDN; unchecked, expansion not decided); E-0187 (deferred commit: stage 1 PASS for Q9 = PW queue repurposed, commit every 9, exactly 6,997,856 B: forced KL vs HX1017+quad T 0.0213 -> 0.0089, S 0.0189 -> 0.0100; width-funded buffer D4F fails; gains on wide heads; stage 2 free-generation accuracy under review v3); E-0188 (write-time correction, stage 1: Omega_bar-QERA rank 8 = oracle (dKL/F 0.89 T / 0.85 S) but, like every removal arm, assumes a dense accumulated correction state (not deployable as is; bounded-state replay pending); static value-side 8-bit sidecar SC8c 0.31 / 0.30 F for 520 B/head (explicit bounded cost; funded all-head test next); scaled causal V 0.43 / 0.36; read-time LMMSE dead; removal along the current query harmful; equal-byte step 2 under review); E-0182/E-0183/E-0181/E-0179 parked for checks.
- Running: E-0188 calibration r1-r3 (gs14).
- Next: E-0187 stage 1 -> stage 2 free generation vs HX1017+quad, GGA+PW, STEP, PACE; per-head damage law D_h(p,w) ~ e_h L_h / p fitted on calibration, tested held-out (route to our per-head price).
- Results (checked): E-0185 matched-energy fold PASS (future-read residual = 87-97 % of forced-window KL at 3.2 % of residual energy; random/unread ~0; repeated removal needed); oracle not circular (r54: half-read basis keeps 0.97 T / 0.93 S of gain on unseen reads, 2-token split, 64-read horizon); no write-time basis reaches oracle (0.73-0.86 vs 0.95). Headroom: exact state vs HX1017+quad pooled +8.3 [4.0, 12.6] (Zebra +13.3, MATH +4.5 n.s.). Price-from-Fisher plan test failed. Weyl subtractive dither diverges (E-0180).
- Codec: quad is ours with a narrow claim (consult 1221-0130-ditherlit); report codec gain separately from cost-model gain.
- Scope (user G-99): long-input deferred; long output (MATH, ZebraLogic, cap 16,384). Gemini disabled. No heuristic layer lists as rules (user 12-21). Replies in Korean.
- Ruled out: stride 1 (G-51), 2-bit-base costs (G-57), head groups (G-62), gradient costs as OUR method (DEC-1217-d), KV first (G-81), JSD as required score (G-87), 16-plan pair gate (review 1221-0345 F6), shorter caps, full error feedback on all 768 heads (12.6 MB > budget).
- Watch --ok: /data-store1 quota ~98 %; gs14 /SSD ~90 % (minimal footprint). Slurm logs node-local, copied at exit (admin 12-21).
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
