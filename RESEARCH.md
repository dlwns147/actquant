# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-18 02:45 KST (PI on gs15, D-133: Slurm / login node down; kit 674b426) (previous: archive/RESEARCH.pre1217_1350.md)

## Now
- Goal status: G-80 state cost model beats published state modeling: NOT MET; KV cost model: NOT MET. Best result vs reference: DP allocator over GGA's own 2K Eq. 8 beats the GGA+PW rule at 7-9 MB (MATH p12 dev: 9.09 MB head +3.7+-1.2; 7 MB group +16..+19) - credited to the allocator, not a cost model; joint KV+state DP ties incumbents (72 -1.4, 82 +1.8, 93 +1.1). Cycles completed (theory -> design -> test vs baseline -> theory): 0. Closed since the last strategy review (1218-state-strategy): state 1 (stc1 PARK), KV 0 since 1218-kv-next. Next authorized action: E-0152 p2 result -> reading -> its branch (DEC-1218-bw); no new derivation before it.
- Method in use: state = DP over GGA's 2K Eq. 8 costs, menu {2,3,4,6,8}, E-0146 four-head screen at >= 4 bit; KV = uniform K3 (KIVI g128 family). No cost model of our own adopted.
- Math target: state - a state precision cost that captures finite-horizon error growth on the codec path (exponential growth seen at 2 and 3 bit, E-0148); open step: separate carry feedback from exogenous accumulation (csx1 blocker) / a 4-bit path (stc1 blocker). KV - kvl1 closed as known; waits for state.
- Reply owed: none.
- Running: Codex reading of E-0152 p3 (process/readings/E-0152-p3).
- reading E-0152-p3 (PI, hypothesis): re-roll - any change at layer l redraws all downstream rounding errors, so M = 2F_l, P = -M, D is mostly one random draw; single swaps cannot judge a cost model / next: null control (base vs itself with a negligible perturbation at layer l), then plans far apart (DEC-1218-ca).
- E-0152 p2 (Codex agrees): no state cost shown to rank equal-byte exchanges (late signs 2K 5/11, 4K 7/11; cost in use 10/11 = constant rule; ranks CI span 0) (DEC-1218-by).
- Next: p3 reading -> null control; then score cak1, srp1 + a simple rank rule on the E-0152 exchanges; E-0150 reading's next (align token ranges on J97183; where cak1 and Eq. 8 differ in sign at fixed KV); Eq. 8 failing late -> derive Eq. 8 + per-head growth rate; replies say a model 'works' only with its validation numbers (D-142).
- Ruled out: stride 1 (G-51 user), 2-bit-base costs (G-57 user), head groups in state costs (G-62 user), gradient costs as OUR method (DEC-1217-d), KV-first while state open (G-81, until 1218-stc1-next).
- Portfolio: last first tests: E-0144 OP-Eq8 (state, retired C-0172), E-0146 (state, retired C-0177), E-0147 (state, closed C-0176); KV: none since E-0137. Facts: fp32 vs 7 MB state +29.9 pt (E-0142); one width exchange moves outputs (TV 0.06) not quality (+-0.0005, E-0147); K3 KV makes state errors ~100x first-order (E-0145).
- Open decisions: DEC-1216-b, -c, -d, DEC-1217-d. To raise with the user: CHARTER Component structure draft.
## Queue (last progress)
- [12-18 04:0x] R: G-79/G-80/G-81 STATE model first (then KV) mixed-precision models beating the best published modeling -> done when both designs are gated and the reply compares them.
- [12-17 13:5x p68/p69] clean single-head state costs from the unquantized model -> head DP -> accuracy vs gradient head DP.
- [12-17 09:5x p65] 72 MB joint loss: interaction term (G-56: head costs rescaled to operating-point group costs, P68HG).
- [12-17 07:2x: blocked until a D1 method beats the incumbent on dev] E-0137 revision; Method-contest prereg for D1 (PM-KVQ / KIVI / GGA+PW at matched measured memory, MATH + ZebraLogic, long-input guardrail).
- Closed (no adoption): lambda picks, DP static pick, front ladder, late switch, write-merge, compact GDN state, eviction, length-schedule joint, per-layer K/V mixing, stride-1 costs, head JSD DP (p51, p64, p66), state menu {2,3,4}, 2-bit-base measurements (p64-p67).

## Recent
- 12-17 07-13h: p64-p68: head costs from a 2-bit base fail; group JSD joint plan ties; bf16 floor found.
