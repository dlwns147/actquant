# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-18 23:47 KST (PI on gsai-login-2, gs15 + Slurm; kit 122ec3c)

## Now
- Goal status: G-80 state cost model beats published state modeling: NOT MET; KV cost model: NOT MET. Best: DP over GGA's own 2K Eq. 8 beats the GGA+PW rule at 7-9 MB (MATH dev: 9.09 MB +3.7+-1.2; 7 MB group +16..+19), credited to the allocator. Cycles completed: 0. Closed since the last strategy review: 0 (DEC-1219-e).
- Plan: G-80: 1219-0246-G_80 (agreed by referee, DEC-1219-h), step S2 of S1 scout -> S2 derivation -> S3 contest (<= 64 GPU-h) -> S4 budgets; scouts 1/1, derivations 1/1, 0 GPU-h. Last result E-0155 p2: whole-plan replay 0.715 vs Eq. 8 0.638, undecided; K3 off gives nearly the same order. Missing link: from error on forced tokens to free-running accuracy.
- Method in use: ours = none; running recipe = DP over GGA 2K Eq. 8, menu {2,3,4,6,8}, four-head screen at >= 4 bit; KV = uniform K3.
- Math target: equation from widths to a benchmark-free state cost that orders equal-byte plans better than Eq. 8.
- Running: derivation process/derivations/tbr1 (author Codex sol, started 04:2x): does the token that a state width makes the sampler write change which equal-byte plan is better. No GPU run.
- Next: tbr1 `derive` -> proof review by Claude; valid with a distinct allocation and resolution within budget -> S3 contest; `known` / blocked / unaffordable -> new joint plan (derivation cap spent). K1 of qphJ kept with its reopen condition (dispositions.md). KV: no test ready.
- Reply owed: none.
- Closed 12-19: lup1, fpt1, ops1 (known), E-0144 p2 (Eq. 8 at K3: 0.683 / 0.660 on two draws, unresolved), E-0154 (C_w 0.681, unresolved). 21 plans confirm only >= 0.91.
- Watch `--ok`: /data-store1 90 % (nothing deleted); p65_chain logs (rc=0).
- Ruled out: stride 1 (G-51), 2-bit-base costs (G-57), head groups in state costs (G-62), gradient costs as OUR method (DEC-1217-d, PI decision), KV first (G-81), JSD as the required score (G-87).
- Open decisions: DEC-1216-b, -c, -d, DEC-1217-d.

## Queue (last progress)
- [12-19 00:5x] R: G-90 cost models from any field: 6 gated in two rounds, none gave a design (lup1 known); strategy review 3 done (DEC-1219-b); fpt1 known; ops1 known; E-0155 p2 undecided; next from the joint plan.
- [12-18 23:5x] R: G-80/G-81 KV cost model: note kvft1 (Codex) = no test now: no candidate differs from the strongest full K/V rival with a clear margin (E-0151 already has DEFECT key score wrong, gradient right on K4V2 vs K3V3). Blocker: a new account of finite K/V error during long decoding -> an area of the next G-90 batch.
- [12-17 13:5x] clean single-head state costs -> head DP -> accuracy vs gradient head DP (p68/p69).
- [12-17 09:5x] 72 MB joint loss: interaction term (G-56, P68HG).
- [12-17 07:2x, blocked until a D1 method beats the incumbent on dev] method-contest prereg for D1 (PM-KVQ / KIVI / GGA+PW).
- Closed (no adoption): lambda picks, DP static pick, front ladder, late switch, write-merge, compact GDN state, eviction, length-schedule joint, per-layer K/V mixing, stride-1 costs, head JSD DP (p51, p64, p66), state menu {2,3,4}, 2-bit-base measurements (p64-p67).

## Recent
- 12-17 07-13h: p64-p68: head costs from a 2-bit base fail; group JSD joint plan ties; bf16 floor found.

## Facts moved from Now (12-18 21:5x)
- JSD is not the plan score (G-87); its sign against accuracy depends on the harness (E-0153 p1). E-0152: any early change redraws downstream errors.
- Portfolio: last first tests: E-0144 OP-Eq8 (state, retired C-0172), E-0146 (state, retired C-0177), E-0147 (state, closed C-0176); KV: none since E-0137. Facts: fp32 vs 7 MB state +29.9 pt (E-0142); one width exchange moves outputs (TV 0.06) not quality (+-0.0005, E-0147); K3 KV makes state errors ~100x first-order (E-0145).
