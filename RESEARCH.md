# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-18 23:47 KST (PI on gsai-login-2, gs15 + Slurm; kit 122ec3c)

## Now
- Goal status: G-80 state cost model beats published state modeling: NOT MET; KV cost model: NOT MET. Best vs reference: DP over GGA's own 2K Eq. 8 beats the GGA+PW rule at 7-9 MB (MATH p12 dev: 9.09 MB head +3.7+-1.2; 7 MB group +16..+19), credited to the allocator; joint KV+state DP ties incumbents. Cycles completed: 0. Closed since the last strategy review: 0 (strategy review 4, DEC-1219-e of 12-19).
- Cycle (state, G-80, G-90): theory = none open (ops1 closed: known, design none); basis = with K3 on, state damage in layers 0-11 shrinks to 0.15-0.30 (E-0128 p73); method = none; strongest baseline = GGA Eq. 8 + same DP (0.638 on the 210 locked 7 MB pairs; also whole-trace NLL); prediction = none frozen; last result = E-0155 p2 (undecided, 0.715); missing link = a per-head equation that gives the whole-plan finite response (K3 not needed).
- Watch `--ok`: /data-store1 90 % (nothing deleted); p65_chain logs (rc=0).
- Running: Codex reading (astra) of E-0155 p2 (process/readings/E-0155-p2).
- Reading E-0144 p2 (PI): Eq. 8 priced at K3 scores 0.683 / 0.660 on two calibration draws vs clean 0.638 / 0.666; the gain appears on one draw only and is as large as the draw change: not resolved / next: none, no variant.
- ops1 (closed, known; Eq. 8 at K3 was already measured in E-0144 p1: 3-4 % of heads change): exact two-term identity for a teacher-relative JSD increment; its cheap diagonal reduction is GGA Eq. 8 computed at K3 = an existing method, so a baseline, not ours; simple K3 rounding with uniform phase amplifies a sub-cell error in mean square (4x at 1/4 cell), so it does not by itself explain the 0.15-0.30 shrink; no plan-level prediction.
- Plan: G-80/G-90 state cost: no plan file; step = E-0155 p1 (does whole-plan replay carry the accuracy order Eq. 8 misses?) -> last result ops1 gave no new cost -> next branch: p1 rho >= 0.91 or paired interval above Eq. 8 = replay carries the order; <= 0.64 = replay scores closed; between = undecided, no variant.
- E-0153 p5: the 7 MB accuracy gap is a cap-hit gap; capped traces that had already stated the right answer carry 48 % [32, 62] of it (boxed only 7 %). A text category, not a cause: drift to other histories gives the same share (Codex reading).
- E-0154: live readout cost C_w 0.681 vs Eq. 8 0.638, +0.043 [-0.070, +0.126]: unresolved, ended, no variant; dominant tokens are not the reason (p2).
- Strategy 4 (DEC-1219-e, Codex's branches adopted): after p1 derive first: why damage appears only after about 2K tokens (H7 vs DB7), from widths, with one frozen exchange forecast; no random-plan grid, no free generation before a named mechanism predicts a direction.
- Closed 12-18/19: irl1, layer epidemic, K1 stop risk (parked), xr3j K2 / K3, lup1 (already inside C_w), fpt1 (known).
- Method in use: state = DP over GGA's 2K Eq. 8, menu {2,3,4,6,8}, E-0146 four-head screen at >= 4 bit; KV = uniform K3.
- Reply owed: none.
- Next: reading -> compare; then framing + derivation per strategy 4 (DEC-1219-e). KV second: no test ready (needs a term a gradient cannot express).
- Reading E-0155 p2 (PI, before Codex): shows: whole-plan replay 0.715 on 210 pairs vs Eq. 8 0.638, +0.077 [-0.146, +0.357] = UNDECIDED; right on 11 of the 12 large misorders, but that list was chosen by the rivals' errors, so it favours any new score; K3 off gives the same order (plan Spearman 0.997), so K3 masking (p73, ops1) is not what Eq. 8 lacks. The executor's sentence that accuracy noise limits 0.715 is not shown (the archive rule expected >= 0.91 from a near-perfect score). / next: no variant; compare the same-trace replay with the same-trace local costs to name the part that differs (finite response, depth, position), from stored files first.
- Archive limit: 21 plans confirm only a near-perfect score (>= 0.91).
- Ruled out: stride 1 (G-51), 2-bit-base costs (G-57), head groups in state costs (G-62), gradient costs as OUR method (DEC-1217-d, a PI decision after user concern G-52, not a user rejection), KV-first while state open (G-81), JSD as the required score (G-87).
- Open decisions: DEC-1216-b, -c, -d, DEC-1217-d.
## Queue (last progress)
- [12-19 00:5x] R: G-90 cost models from any field: 6 gated in two rounds, none gave a design (lup1 known); strategy review 3 done (DEC-1219-b); fpt1 known; ops1 in review; E-0155 p1 running.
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
