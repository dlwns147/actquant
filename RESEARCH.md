# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-18 23:47 KST (PI on gsai-login-2, gs15 + Slurm; kit 122ec3c)

## Now
- Goal status: G-80 state cost model beats published state modeling: NOT MET; KV cost model: NOT MET. Best vs reference: DP over GGA's own 2K Eq. 8 beats the GGA+PW rule at 7-9 MB (MATH p12 dev: 9.09 MB head +3.7+-1.2; 7 MB group +16..+19), credited to the allocator; joint KV+state DP ties incumbents. Cycles completed: 0. Closed since the last strategy review: 1 (K1, cst1; review DEC-1218-cv of 12-18).
- Cycle (state, G-80, G-90): theory = none alive (cst1 reviewed: correct but known, a case of vsp1; K1 parked, DEC-1218-cw); method = none; strongest baseline = GGA Eq. 8 + same DP (0.638 on the 210 locked 7 MB pairs; also whole-trace NLL); prediction = none frozen; last result = E-0153 p5 (below); missing link = an imported model whose equal-byte choice reverses Eq. 8 on the native path above replay noise.
- Watch notes: /data-store1 at 90 % (nothing deleted) and the three p65_chain logs on gs15 (rc=0, no local folder) are known: `--ok` both.
- Running: batch scouts/261218-2353-xr3j ended 00:00 with 3 candidates (K1 merge swamping knee as state price; K2 late state writes move earlier keys through the shared K3 scale; K3 stored KV value error as a common-cause error). Pre-gate attacks running (attack_by_codex.md, attack_by_claude.md) -> author answers -> both value gates -> dispositions.
- E-0153 p5: the 7 MB accuracy gap is a cap-hit gap; capped traces that had already stated the right answer carry 48 % [32, 62] of it (boxed only 7 %). A text category, not a cause: drift to other histories gives the same share (Codex reading).
- E-0154: live readout cost C_w 0.681 vs Eq. 8 0.638, +0.043 [-0.070, +0.126]: unresolved, ended, no variant; dominant tokens are not the reason (p2).
- Closed today: irl1 recall information loss (= weighted readout MSE for a fixed network), layer epidemic (triangular transmission), K1 stop / continue risk (parked: no measurable link to branch value yet).
- Method in use: state = DP over GGA's 2K Eq. 8, menu {2,3,4,6,8}, E-0146 four-head screen at >= 4 bit; KV = uniform K3.
- Reply owed: none.
- Next: batch xr3j ends -> candidates gated by both -> survivors to a derivation (state first, KV second); no GPU work until one has a frozen reversal of Eq. 8 or of the strongest K/V rival.
- Archive limit: 21 plans confirm only a near-perfect score (>= 0.91).
- Ruled out: stride 1 (G-51), 2-bit-base costs (G-57), head groups in state costs (G-62), gradient costs as OUR method (DEC-1217-d, a PI decision after user concern G-52, not a user rejection), KV-first while state open (G-81), JSD as the required score (G-87).
- Open decisions: DEC-1216-b, -c, -d, DEC-1217-d.
## Queue (last progress)
- [12-18 23:5x] R: G-90 state and KV cost models imported from any field: first round 3 gated, 0 alive; batch xr3j running -> done when its candidates are gated, disposed and reported.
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
