# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-18 21:50 KST (PI on gsai-login-2, Slurm; kit a7c87c6) (previous: archive/RESEARCH.pre1217_1350.md)

## Now
- Goal status: G-80 state cost model beats published state modeling: NOT MET; KV cost model: NOT MET. Best vs reference: DP over GGA's own 2K Eq. 8 beats the GGA+PW rule at 7-9 MB (MATH p12 dev: 9.09 MB head +3.7+-1.2; 7 MB group +16..+19), credited to the allocator; joint KV+state DP ties incumbents. Cycles completed: 0. Closed since the last strategy review: 1 (stc1 PARK).
- Cycle (state, G-80): theory = rwe1 (C_w: gradient-weighted readout error accumulated over a generic 16K stream, codec path; agreed with Codex); method = none yet (candidate: whole-plan score reranking DP plans); strongest baseline = GGA Eq. 8 + same DP (rivals: 16K Eq. 8, clean-snapshot propagation, long-memory rule); frozen prediction = missing (C_w prefers DG82, 2K Eq. 8 D82); last result = Eq. 8 orders broad plans 0.90, fails at 7 MB; budget 10 GPU-h, spent 2.3; missing link = theory.
- Method in use: state = DP over GGA's 2K Eq. 8, menu {2,3,4,6,8}, E-0146 four-head screen at >= 4 bit; KV = uniform K3.
- Reply owed: none.
- Running (no GPU job): rwe1 revision 1 = VALID for a fixed event schedule (review_2) -> rev_2 ended: its author finds no usable live or cadence certificate and design `none` (reduces to direct clamped replay), proposes PARK as a deployment selector; fresh Claude review_3 running (DEC-1218-cr); E-0153 p4 read by both (DEC-1218-cq): common-cell rule locked, a frozen score needs about >= 0.91 (Eq. 8 2K 0.638, ceiling 0.96-0.99), a miss is unresolved, not refuted.
- Next: (1) review of rwe1 rev_2; (2) condition or lawful deciding observation -> executor builds the capture code; neither -> PARK, strategy review; (3) freeze forecasts -> replay pilot (<= 6 GPU-h; gs15 GPUs first, D-147: 1, 2, 4-7 free at 22:0x; independent streams also on Slurm RTXPro6000 at the same time; move notes process/handover_gs15_to_slurm_1218.md) -> archive ranking -> new equal-byte plans, two held-out tasks. Drop C_w if a resolved comparison favours the strongest rival. GPU lanes stay empty until (3): nothing is locked to run.
- E-0153: 7 MB archive (22 plans) confirms only a near-perfect score (~0.90; Eq. 8 2K 0.64, long-memory 0.38); the MATH gap is a cap-hit gap (312/319 pairs >= 80 %).
- Ruled out: stride 1 (G-51), 2-bit-base costs (G-57), head groups in state costs (G-62), gradient costs as OUR method (DEC-1217-d), KV-first while state open (G-81), JSD as the plan score (G-87).
- Blocker risk: csx1 (error-dependent write residual) may return (rwe1 item 3).
- Open decisions: DEC-1216-b, -c, -d, DEC-1217-d.
## Queue (last progress)
- [12-18 22:0x] KV cost model (no KV first test since E-0137; Codex 1218-rwe1-next): after the rwe1 verdict, a batch on how KV quantization error accumulates over long decoding; G-81 keeps state first.
- [12-18 21:5x] predictive assessment (or a reasoned none) for the valid models cak1 and srp1: Codex names the test or the reason at the rwe1 review wake.
- [12-18 04:0x] R: G-79/G-80/G-81 STATE model first (then KV) mixed-precision models beating the best published modeling -> done when both designs are gated and the reply compares them.
- [12-17 13:5x p68/p69] clean single-head state costs from the unquantized model -> head DP -> accuracy vs gradient head DP.
- [12-17 09:5x p65] 72 MB joint loss: interaction term (G-56: head costs rescaled to operating-point group costs, P68HG).
- [12-17 07:2x: blocked until a D1 method beats the incumbent on dev] E-0137 revision; Method-contest prereg for D1 (PM-KVQ / KIVI / GGA+PW at matched measured memory, MATH + ZebraLogic, long-input guardrail).
- Closed (no adoption): lambda picks, DP static pick, front ladder, late switch, write-merge, compact GDN state, eviction, length-schedule joint, per-layer K/V mixing, stride-1 costs, head JSD DP (p51, p64, p66), state menu {2,3,4}, 2-bit-base measurements (p64-p67).

## Recent
- 12-17 07-13h: p64-p68: head costs from a 2-bit base fail; group JSD joint plan ties; bf16 floor found.

## Facts moved from Now (12-18 21:5x)
- JSD is not the plan score (G-87); its sign against accuracy depends on the harness (E-0153 p1). E-0152: any early change redraws downstream errors.
- Portfolio: last first tests: E-0144 OP-Eq8 (state, retired C-0172), E-0146 (state, retired C-0177), E-0147 (state, closed C-0176); KV: none since E-0137. Facts: fp32 vs 7 MB state +29.9 pt (E-0142); one width exchange moves outputs (TV 0.06) not quality (+-0.0005, E-0147); K3 KV makes state errors ~100x first-order (E-0145).
