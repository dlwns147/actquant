# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-18 23:47 KST (PI on gsai-login-2, gs15 + Slurm; kit 122ec3c)

## Now
- Goal status: G-80 state cost model beats published state modeling: NOT MET; KV cost model: NOT MET. Best: DP over GGA's own 2K Eq. 8, credited to the allocator: against the GGA+PW rule 7 MB +27.8 MATH / +37.7 Zebra (E-0168); 9.1 MB MATH +1.5 n.s., Zebra +3.5 [0.03, 7.05]; 10.1 MB the rule nominally ahead. Cycles completed: 0. Closed since the last strategy review: 1 (tbr1).
- Plan: G-80: 1220-1342-G_80 (Codex's, agreed 13:4x; covers the PI draft; user G-107/G-108 model first): S1 idea cycle on per-head width COST models derived under actual quad/PW writeback (reduction checks vs GGA/PACE/STEP, a real equal-byte swap ordered differently from Eq. 8, held-out replay check, then frozen DP plans vs G7/DB7/HX1017/R6 with quad at 6,998,368 B); S2 native published controls (GGA+PW, STEP+PW 9.1 MB, PACE-4/8 10.9 MB); S3 E-0176 finish. Idea cycle 1220-1342-G_80-S1 running.
- Method in use: ours = none; running recipe = DP over GGA 2K Eq. 8, menu {2,3,4,6,8}, four-head screen at >= 4 bit; KV = uniform K3.
- Math target: equation from widths to a benchmark-free state cost that orders equal-byte plans better than Eq. 8. E-0168 reading (process/readings/E-0168-p4): next derivation = first-passage split (stop after a correct answer vs path change), for the replan.
- Scope (user G-99, 12-20 05:0x): long-input tasks deferred; long output (MATH, ZebraLogic) only; RULER guards in E-0169/E-0170 read as not measured.
- Reply owed: none. G-97: codec may change if hardware-friendly. Kit 3535a09 (12-20 06:2x).
- Ruled out: stride 1 (G-51), 2-bit-base costs (G-57), head groups in state costs (G-62), gradient costs as OUR method (DEC-1217-d), KV first (G-81), JSD as the required score (G-87).
- Open decisions: DEC-1216-b, -c, -d, DEC-1217-d.
- Watch --ok: /data-store1 user quota 1,951 of 2,000 GB (98 %); rloop's own share 48 GB (models 8.8, venvs 8.9, experiment outputs); the rest is the user's other data: nothing deleted, user told 12:4x.
- Results 12-20: E-0169 (HX1017 +14.1/+9.8 over DB7), E-0170 (quad on DB7: MATH +16.3, Zebra finished accuracy down), E-0171 (bit-identical engine speedup: rtn 6,438 tok/s first 30 s, quad 86 % of bar), E-0172 (empty-history selector: HX1017 ~ R6 tied; Eq. 8 does not order exits), E-0173 (SR-q/B2 retired at replay gate; quad at HX1017: MATH 77.8 vs 66.2, Zebra 85.9 vs 78.2, Zebra finished accuracy unchanged), E-0174 (A1 decode-cadence pricing >= 164 GPU-h: closed). All read by Codex (process/readings/).
- Reviews 1220-0736 / 0840 / 0935 answered (DEC-1220-j/k/l). Amendments: E-0172 tie rule, E-0173 analysis, E-0174 24k tok/s gate, E-0176 v2/v3 locks.
- Running 12:4x (why -> ends): E-0176 2x2 generation finished 13:42 (16 lines), p5 scores (score176 parse crash fixed; CPU) -> ~14:30; E-0177 p1 (plan S2) native published controls GGA+PW 7 MB / STEP+PW 9.1 MB / PACE-4/8 10.9 MB vs Eq. 8 DP at matched caps, nearest and quad, fresh E-0172 items, gs15:1-7 -> evening; idea cycle 1220-1342-G_80-S1 (width cost models) running; E-0175 gs15:0 -> ~17:00.
- Next: E-0175 + E-0176 readings; S2 result decides S3 (mid-history swaps) or replan (S4 closed with E-0174); HX1017 vs R6 tied verdict waits for the replan; SR-q/B2 shared-defect cause unknown (affects whether stochastic rounding was tested fairly).
- User G-107/G-108 (13:3x-13:4x): no model progress; consult with Codex (process/consults/1220-1345): both agree the main cause is plan choice (width modelling pushed behind A1 at S4 of 1220-0838); kit issues filed: 261220-1341-actquant-c683 (idea cycle drops candidates on unmeasured point forecasts), -cbd8 (plan validator does not keep a modelling step alive across failure branches), plus derivation-cannot-be-S1. Replan 1220-1342-G_80 (Codex astra blind; PI draft: S1 idea cycle limited to width COST models derived under actual quad/PW writeback, kept/dropped by measured forced-replay checks; S2 DP over the cost + quad vs Eq. 8+quad and HX1017+quad; S3 E-0176). Goal card updated (model first).
- Result 14:04 E-0176 (user G-106; 360 MATH + 183 fresh Zebra x 2 seeds, 4 arms): state error explains the caps: state effect at K3 / joint cap gap = 0.95 [0.78, 1.14] MATH, 0.91 [0.82, 0.99] Zebra (caps DB7/K3 81.0 % vs A0 65.6 % MATH, 49.2 vs 14.5 % Zebra); KV@DB7, KV@fp32, interaction all unresolved (MDE 3-8 pp, not 'no effect'); state restore transitions mostly capped->correct (MATH 111 vs 11 back); caps are open-thinking (never close </think>), MATH 0/583 DB7 caps have the gold boxed; ~half of MATH caps loop, earlier under DB7. Reading process/readings/E-0176-p1 (astra).
- Running 14:1x: E-0178 p4 (14:5x): p3 built the B1/B2 code (rep178, b2probe178, dp178, heldcheck178; replay split locked e4caeeba) but its Slurm jobs wait until 21:17 / tomorrow; p4 runs the same pipeline on gs15 GPU 0 when E-0175's last line ends (capture -> self-tests -> timing -> calibration -> frozen DP -> held-out check). E-0177 p1 main 36 lines on gs15:1-7 (15-25 GPU-h projected), chain scores at the end.
- Reading E-0176-p1 (Codex astra, 14:06): winner none; state restoration has positive simultaneous lower bounds at both KV precisions and jointly on both tasks: retain the state pathway; exit pricing stays suspended; plan S3 branch -> replan after S1/S2.
- E-0178 slurm: Slurm jobs 1847709/1847741 cancelled by PI after p4's login watcher died; chain178 on gs15 GPU 0 waits for E-0175's last line (ETA 20:00).
- E-0178 cap fail: chain178 cap-t0 died 15:09 (device-side index assert in fq125 fused_decode, fp32 plan); retry exec_p5 (fix by shadow copy, relaunch chain on gs15 GPU 0).
- E-0175 done: generation finished 15:03 (worker rc 0); exec_p5 scores Weyl/SR vs quad at HX1017 widths, no GPU.
- E-0175 result: Weyl/SR at HX1017 widths: MATH -11.2 / -10.4 pp vs quad (= nearest level), Zebra -5.0 / -6.8 vs quad; plain SR replay error ~3.3x nearest yet nearest-level accuracy (results/probes/p5.md); reading E-0175-p5 (astra) running.
- E-0175 closed: reading E-0175-p5 (astra) agrees with the PI: published Weyl/SR = nearest level, quad strongest; rounding line ends (no more rounding variants); replay error alone must not retire an accuracy candidate; S2 first step = reconcile the three HX1017 byte ledgers.
- E-0178 p5: capture crash = stale compaction index at dummy batch len = MML (vllm113 shadow clamp, identity in range); chain2 past codec oracle (bit-equal), B2 teacher top-1 1.00, corrected projection 32.9 GPU-h (p4's gate had passed on a CAPWALL parse bug); open before any verdict: B1 vs engine's own state not built, B2 costs from 10 probes; calibration -> freeze -> held-out, ETA 20:36.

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
