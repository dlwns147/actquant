# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-18 21:50 KST (PI on gsai-login-2, Slurm; kit a7c87c6) (previous: archive/RESEARCH.pre1217_1350.md)

## Now
- Goal status: G-80 state cost model beats published state modeling: NOT MET; KV cost model: NOT MET. Best vs reference: DP over GGA's own 2K Eq. 8 beats the GGA+PW rule at 7-9 MB (MATH p12 dev: 9.09 MB head +3.7+-1.2; 7 MB group +16..+19), credited to the allocator; joint KV+state DP ties incumbents. Cycles completed: 0. Closed since the last strategy review: 2 (stc1, rwe1 clamped selector PARK).
- Cycle (state, G-80): theory = rwe1, valid but PARKED as clamped selector (C_w: gradient-weighted readout error accumulated over a generic 16K stream, codec path; agreed with Codex); method = none yet (candidate: whole-plan score reranking DP plans); strongest baseline = GGA Eq. 8 + same DP (rivals: 16K Eq. 8, clean-snapshot propagation, long-memory rule); frozen prediction = E-0154 (C_w Spearman >= 0.91 vs Eq. 8 0.638; judgment); last result = Eq. 8 orders broad plans 0.90, fails at 7 MB; budget 10 GPU-h, spent 2.3; missing link = test result (E-0154), then a design of our own.
- Method in use: state = DP over GGA's 2K Eq. 8, menu {2,3,4,6,8}, E-0146 four-head screen at >= 4 bit; KV = uniform K3.
- Reply owed: none.
- E-0154 p1 ended 23:38 (5.5 GPU-h): live C_w Spearman 0.681 [0.474, 0.816] vs Eq. 8 2K 0.638; paired +0.043 [-0.070, +0.126] -> UNRESOLVED by the pre-set rule, no variant. Not its own noise (stream reliability 0.93). Unweighted 0.482, full-gradient diagnostic 0.677. Two tokens carry 51 % of C_w per stream; layers 0-5 carry 60 %. Clean-propagation rival not built.
- Reading E-0154-p1 (Codex astra): unresolved, no gain shown over Eq. 8 or over the unweighted cost; no selector, no new variant; agrees with the PI (C_w not our cost). Its one last check (do the dominant tokens cause the misorders) = E-0154 p2, running.
- E-0153 p5: right answer already stated in capped rows carries 48 % [32, 62] of the 7 MB cap gap (boxed only 7 %) -> pre-set rule: the eight-pair stop/continue smoke (K1, Codex) is worth running; Codex reading running.
- irl1 (recall information loss, G-90) valid, STOPPED: for a fixed network it is a weighted readout MSE, and the recall target is a convention (DEC-1218-cu). Third closure since the last strategy review.
- Strategy review done (DEC-1218-cv), closure count back to 0: from local readout error to the stopping decision. Running: derivation cst1 (does a benchmark-free stop / continue risk have the sign of the plan effect); it can cancel K1's eight-pair smoke. E-0154 p2: dominant tokens are not the cause of C_w's misorders; C_w ended.
- Next: cst1 (a) -> smoke on gs15; (b) -> park K1, back to the search (G-90). In parallel: KV first-test brief (DEFECT row with a competing model and a frozen disagreement).
- E-0153: 7 MB archive (22 plans) confirms only a near-perfect score (~0.90; Eq. 8 2K 0.64, long-memory 0.38); the MATH gap is a cap-hit gap (312/319 pairs >= 80 %).
- Ruled out: stride 1 (G-51), 2-bit-base costs (G-57), head groups in state costs (G-62), gradient costs as OUR method (DEC-1217-d), KV-first while state open (G-81), JSD as the plan score (G-87).
- Blocker risk: csx1 (error-dependent write residual) may return (rwe1 item 3).
- Open decisions: DEC-1216-b, -c, -d, DEC-1217-d.
## Queue (last progress)
- [12-18 23:3x] R: G-90 state cost models imported from any research field (PI + Codex blind proposals -> both gates) -> done when the gated designs are compared in a reply and the survivor goes to a derivation. Gated 23:34: derivation irl1 (recall information loss) and E-0153 p5 (missed stop vs drift) running; epidemic model dropped.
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
