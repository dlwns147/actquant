# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-18 23:47 KST (PI on gsai-login-2, gs15 + Slurm; kit 122ec3c)

## Now
- Goal status: G-80 state cost model beats published state modeling: NOT MET; KV cost model: NOT MET. Best: DP over GGA's own 2K Eq. 8, credited to the allocator: against the GGA+PW rule 7 MB +27.8 MATH / +37.7 Zebra (E-0168); 9.1 MB MATH +1.5 n.s., Zebra +3.5 [0.03, 7.05]; 10.1 MB the rule nominally ahead. Cycles completed: 0. Closed since the last strategy review: 1 (tbr1).
- Plan: G-80: 1220-0838-G_80 (referee's plan A revised, agreed 08:5x; user G-106): S1 rounding contest E-0173 + E-0175 published Weyl/SR at HX1017 widths; S2 2x2 restore from prefill (DB7 vs fp32 state x K3 vs bf16 KV, E-0176); S3 mid-history cache swaps at 2K/8K; S4 E-0174 A1 only if S2/S3 support a post-conclusion state exit effect.
- Method in use: ours = none; running recipe = DP over GGA 2K Eq. 8, menu {2,3,4,6,8}, four-head screen at >= 4 bit; KV = uniform K3.
- Math target: equation from widths to a benchmark-free state cost that orders equal-byte plans better than Eq. 8. E-0168 reading (process/readings/E-0168-p4): next derivation = first-passage split (stop after a correct answer vs path change), for the replan.
- Scope (user G-99, 12-20 05:0x): long-input tasks deferred; long output (MATH, ZebraLogic) only; RULER guards in E-0169/E-0170 read as not measured.
- Reply owed: none. G-97: codec may change if hardware-friendly. Kit 3535a09 (12-20 06:2x).
- Ruled out: stride 1 (G-51), 2-bit-base costs (G-57), head groups in state costs (G-62), gradient costs as OUR method (DEC-1217-d), KV first (G-81), JSD as the required score (G-87).
- Open decisions: DEC-1216-b, -c, -d, DEC-1217-d.
- Watch --ok: /data-store1 95 % (shared quota; nothing of ours deleted).
- Closed 12-20: E-0169 (A1 rejected; HX1017 +14.1/+9.8 over DB7 at equal bytes), E-0170 (quad dither MATH +16.3, Zebra +2.3 n.s., Zebra finished-item accuracy 97.5 -> 85.7). Readings: process/readings/E-0169-p5, E-0170-fin.
- Reviews: 1220-0736 / 1220-0840 answered (DEC-1220-j/k); 1220-0935 answered DEC-1220-l (10:4x): E-0176 p1 stopped before any compared row (bf16-KV arms still K3 in prefill), p2 fixes prefill width + bf16 parity gate, seed-split length bins, gold-before-cap split, KV-only/interaction decision with MDE; E-0174 closes unless p5 measures >= 24k forced tok/s (experiments/E-0174/results/amend_gate174.json).
- Running 09:2x: E-0174 p5 (opus, same failure twice): decode-cadence fork harness crashed in p4 (tensor size 64 vs 1 in a per-token step); fix on the engine's own step path, rerun oracle/timing/projection; Slurm 1, <= 1 GPU-h; qualification only (plan S1), no pricing before E-0176.
- Next: E-0172 release (~11:00) frees gs15 for E-0175/E-0176; then S3 (mid-history swaps at 2K/8K) once E-0176 shows a resolved effect.
- Result 09:59 E-0171 p1 (engine speed, bit-identical): decode step rtn 43.9 -> 39.7 ms, quad 51.5 -> 49.5 ms (Markstein reciprocal division, sha unchanged); first-30 s tok/s rtn 6,438 (bar 6,000 met), quad 5,165 (86 %); 300 s window rtn 4,679 / quad 3,795. Quad gap = hash ~4.8 ms + dither arithmetic ~3.9 ms; a psi lookup table reaches ~98 % but changes bits (not applied). Reading: process/readings/E-0171-p1 (Codex sol). GPU 0 released -> E-0175 p4 chain.
- Reading E-0171-p1 (Codex sol, 10:0x): winner none; psi-reuse premise wrong (two builds time alike); quad state kernel +63.6 % over rtn in the retained build, register spills a contributor; next = S1 HX1017 qualification of each rounding arm (oracle, phase, bytes, sustained tok/s on refilled work) before verdict; psi-table build barred (changes bits). E-0171 closed.
- Running 08:1x: E-0173 p4 (12:1x, no GPU): collect + locked analysis (nearest vs quad scored; SR-q/B2 retired at the replay gate). E-0176 p3 chain in its throughput/cost stage on gs15:3,5,6 (preflight 8/8 rows ok, kvw gate ok; a3/a4 bf16 rows 602 MiB, 96 per GPU), then main. E-0175 scoring gs15:0 (4 of ~12 lines). gs15:1,2,4,7 free.
- Result 10:4x E-0172 p1 (fresh inputs, 22.3 GPU-h): empty-history selector over 16 byte-neutral plans x 512 new DeepScaleR prompts x 2 seeds: HX1017 best (missing-exit 0.876), runner-up R6 (new, HX1017 family) 0.886, gap 0.98 pp, SE 0.80 -> tied {HX1017, R6} (amended rule: score both); HX1017 vs DB7 -3.81 +- 0.92 pp; Eq. 8 does not order plans by exits. MATH manifest only 441 fresh items (pool used up); Zebra 546. Reading process/readings/E-0172-p1 (Codex sol).
- Closed 12-20 10:4x: E-0174 (A1 per-head decode-cadence exit pricing: >= 164 GPU-h vs 18 gate; fork harness bit-exact; batch vs single exit-probability noise ~1e-5 = one head move). Plan 1220-0838 S4 branch 'projected cost over 18 GPU-h -> close A1, replan' is taken; replan waits for S1 (E-0173/E-0175) and S2 (E-0176) results so it uses them.
- Reading E-0172-p1 (Codex sol, 10:38): winner none; stop selection-only probing; freeze HX1017 and R6 (tied) for one gated paired verdict when the plan allows; MATH panel short (441) to be resolved against locked eligibility.
- Result 11:5x E-0173 replay gate (frozen, before scoring): SR-q and B2 both fail: replay state error vs fp32 at step 63/127/255 is ~3-4x rtn and quad (zebra capture: rtn 0.32/0.43/0.52, quad 0.32/0.37/0.39, srq 1.18/1.70/...); all their score lines GATE_FAIL. Only nearest and quad are scored (gs15:1,7); our two computed-rounding remedies are retired by the trial's own gate. Reading when scoring ends.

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
