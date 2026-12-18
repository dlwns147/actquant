# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-18 02:45 KST (PI on gs15, D-133: Slurm / login node down; kit 674b426) (previous: archive/RESEARCH.pre1217_1350.md)

## Now
- Goal status: G-80 state cost model beats published state modeling: NOT MET; KV cost model: NOT MET. Best result vs reference: DP allocator over GGA's own 2K Eq. 8 beats the GGA+PW rule at 7-9 MB (MATH p12 dev: 9.09 MB head +3.7+-1.2; 7 MB group +16..+19) - credited to the allocator, not a cost model; joint KV+state DP ties incumbents (72 -1.4, 82 +1.8, 93 +1.1). Cycles completed (theory -> design -> test vs baseline -> theory): 0. Closed since the last strategy review: 1 (stc1 PARK).
- Cycle (state, G-80): theory = open (vsp1 valid, its price too noisy); candidate = Eq. 8 + error-growth term, benchmark-free (G-89); method = head DP over it; strongest baseline = GGA Eq. 8 with the same DP; frozen prediction = missing; last result = Eq. 8 orders broad plans (0.90), ties at 7 MB where accuracy differs by up to 28 points; budget 10 GPU-h, spent 2.3; missing link = theory.
- Method in use: state = DP over GGA's 2K Eq. 8 costs, menu {2,3,4,6,8}, E-0146 four-head screen at >= 4 bit; KV = uniform K3 (KIVI g128 family). No cost model of our own adopted.
- Math target: state - a state precision cost that captures finite-horizon error growth on the codec path (exponential growth seen at 2 and 3 bit, E-0148); blockers: csx1 (feedback vs exogenous), stc1 (4-bit path). KV waits.
- Reply owed: none.
- Running: Codex reading of E-0153 p1 + p2 (process/readings/E-0153-p1p2); discussion round 4 on the benchmark-free state cost (process/consults/1218-2015/new_4, D-146).
- E-0153: Eq. 8 orders equal-byte plans like accuracy in 0.90 of decisive pairs (long-memory rule 0.84, not separable); errors sit at 7 MB (sums tie, accuracy 28-56 %) = headroom. p2: the MATH gap is a cap-hit gap (312/319 pairs >= 80 %). PI reading: a late failure to stop; next = derive the cost, not more records (DEC-1218-cn).
- JSD is not the plan score (G-87); its sign against accuracy depends on the harness (E-0153 p1). E-0152: any early change redraws downstream errors.
- Next: converge with Codex -> direct-start derivation of the agreed cost (user G-89) -> proof review -> retrodiction on stored 7 MB plans vs Eq. 8 and the long-memory rule -> frozen forecasts on new plans, two tasks.
- Ruled out: stride 1 (G-51 user), 2-bit-base costs (G-57 user), head groups in state costs (G-62 user), gradient costs as OUR method (DEC-1217-d), KV-first while state open (G-81, until 1218-stc1-next).
- Portfolio: last first tests: E-0144 OP-Eq8 (state, retired C-0172), E-0146 (state, retired C-0177), E-0147 (state, closed C-0176); KV: none since E-0137. Facts: fp32 vs 7 MB state +29.9 pt (E-0142); one width exchange moves outputs (TV 0.06) not quality (+-0.0005, E-0147); K3 KV makes state errors ~100x first-order (E-0145).
- Open decisions: DEC-1216-b, -c, -d, DEC-1217-d.
## Queue (last progress)
- [12-18 04:0x] R: G-79/G-80/G-81 STATE model first (then KV) mixed-precision models beating the best published modeling -> done when both designs are gated and the reply compares them.
- [12-17 13:5x p68/p69] clean single-head state costs from the unquantized model -> head DP -> accuracy vs gradient head DP.
- [12-17 09:5x p65] 72 MB joint loss: interaction term (G-56: head costs rescaled to operating-point group costs, P68HG).
- [12-17 07:2x: blocked until a D1 method beats the incumbent on dev] E-0137 revision; Method-contest prereg for D1 (PM-KVQ / KIVI / GGA+PW at matched measured memory, MATH + ZebraLogic, long-input guardrail).
- Closed (no adoption): lambda picks, DP static pick, front ladder, late switch, write-merge, compact GDN state, eviction, length-schedule joint, per-layer K/V mixing, stride-1 costs, head JSD DP (p51, p64, p66), state menu {2,3,4}, 2-bit-base measurements (p64-p67).

## Recent
- 12-17 07-13h: p64-p68: head costs from a 2-bit base fail; group JSD joint plan ties; bf16 floor found.
