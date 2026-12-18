# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-18 02:45 KST (PI on gs15, D-133: Slurm / login node down; kit 674b426) (previous: archive/RESEARCH.pre1217_1350.md)

## Now
- Goal status (G-80: our state cost model beats published state modeling?): NOT MET. Best result vs reference: DP allocator over GGA's own 2K Eq. 8 costs beats the GGA+PW rule at 7-9 MB (MATH p12 dev: 9.09 MB head +3.7+-1.2; 7 MB group +16..+19) - credited to the allocator, not to a cost model. Joint KV+state DP ties incumbents (72 -1.4, 82 +1.8, 93 +1.1). Method adopted: none.
- Closed without meeting G-80 since the last strategy review (1218-state-strategy, DEC-1218-bg): 0. Before it: 13+ price candidates. csx1 blocker after 3 rounds: numerical y_t, n_t, b_t from captured inputs (feedback vs exogenous accumulation) - PARK. KV (G-80 second): ksm1 known (G-0178), count 1.
- Running: kvl1 rev_1 (fresh author call; reading's next: rank-reversal condition vs KVTuner / full K/V-gradient rival in a minimal g128 case, else PARK). E-0149 pilot: equal-byte odd-layer K4V2 worse than uniform K3V3 by +2.28e-3 JSD (one 16K doc, 16/16 blocks); 0.147 GPU-h/doc. stc1 PARK.
- Next: kvl1 rev_1 -> fresh proof review (validity, forecast readiness) -> table; a locked reversal condition -> exchange set + measurement (~1.2 GPU-h for 8 docs).
- PI proposal (user 16:3x 'is the modeling checked for prediction?'): no systematic predictive validation of Eq. 8 or any candidate exists. Build a held-out prediction test for state cost models (equal-byte exchanges/plans; measured effect vs fp32-state reference; sign accuracy and rank correlation for Eq. 8 vs candidates) = the measurable form of G-80. To the Codex consult after 1218-stc1-next.
- Facts for the state model: fp32 vs 7 MB state +29.9 pt (E-0142); L22 h16 error grows ~exponentially over 4K tokens at 2 bit (R 8,831) and 3 bit (33.1) (E-0148); one width exchange moves outputs (TV 0.06, W=1) but not the distance to the reference (+-0.0005, step-level cancellation, E-0147); K3 KV makes state errors ~100x first-order (E-0145); group JSD costs work (p65); state 8 bit + PW = fp32 (p60).
- Ruled out (user): stride 1 (G-51), 2-bit-base costs (G-57), head groups in state costs (G-62); gradient costs as OUR method (DEC-1217-d).
- Open decisions: DEC-1216-b, -c, -d, DEC-1217-d. To raise with the user: CHARTER Component structure draft.
## Queue (last progress)
- [12-18 04:0x] R: G-79/G-80/G-81 STATE model first (then KV) mixed-precision models beating the best published modeling -> done when both designs are gated and the reply compares them.
- [12-17 13:5x p68/p69] clean single-head state costs from the unquantized model -> head DP -> accuracy vs gradient head DP.
- [12-17 09:5x p65] 72 MB joint loss: interaction term (G-56: head costs rescaled to operating-point group costs, P68HG).
- [12-17 07:2x: blocked until a D1 method beats the incumbent on dev] E-0137 revision; Method-contest prereg for D1 (PM-KVQ / KIVI / GGA+PW at matched measured memory, MATH + ZebraLogic, long-input guardrail).
- Closed (no adoption): lambda picks, DP static pick, front ladder, late switch, write-merge, compact GDN state, eviction, length-schedule joint, per-layer K/V mixing, stride-1 costs, head JSD DP (p51, p64, p66), state menu {2,3,4}, 2-bit-base measurements (p64-p67).

## Recent
- 12-17 07-13h: p64-p68: head costs from a 2-bit base fail; group JSD joint plan ties; bf16 floor found.
