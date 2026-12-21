# E-0184 Exp 1: WHEN and ceiling of same-history state swaps (DB7/K3, E-0176 histories) — scored against prereg.md (sha256 01db1c93...)

Raw: gs15 /SSD/actquant_rloop/E-0184/out/exp1_*.jsonl (11 jobs, all rc 0, 3.32 GPU-h incl. smoke), rows results/exp1_rows.jsonl,
tables results/exp1_tables.{json,md} (code/ana1_184.py; bootstrap over histories, 4,000 resamples). Harness validated in Exp 0.
Strata: Qcap = QL + QO (24 a1 histories that capped while a2 answered the same item+seed correctly), QF 8, FH 16 (a2 histories).
nostop = no <|im_end|> by 16,384 generated tokens on the free full-cap row (seed k=0, common random numbers across arms).

## Full-cap rows: nostop, arm - control (95% CI), n histories
| point (t_b) | R1 full fp32 | R2 state-only fp32 | R3 one-shot fp32, re-quantised | R5 stop quantising (past error kept) | R0 level |
|---|---|---|---|---|---|
| p0 (1, after prefill), n=24 | -58 [-79, -38] | -62 [-79, -42] | -12 [-29, 0] | -54 [-75, -33] | 83 % |
| p1 (1024), n=24 | -67 [-83, -46] | -62 [-79, -42] | +4 [-12, +21] | -62 [-79, -42] | 79 % |
| p2 (onset-512), subset n=6 | -83 [-100, -50] | -83 [-100, -50] | -17 [-50, 0] | -67 [-100, -33] | 100 % |
| p3 (onset+256, inside the loop), subset n=6 | -50 [-83, -17] | -33 [-67, 0] | -17 [-50, 0] | -33 [-67, 0] | 83 % |

| point, FH n=16 (p2/p3 n=4) | H1 full quantised | H2 state-only quantised | H5 own state quantised from t_b on | H4 quantised value once, fp32 after | H0 level |
|---|---|---|---|---|---|
| p0 | +62 [+38, +88] | +62 [+38, +88] | +69 [+44, +88] | 0 [-31, +31] | 25 % |
| p1 | +50 [+25, +75] | +44 [+19, +69] | +38 [+12, +62] | 0 [-19, +19] | 25 % |
| p3 (te-64) | +50 [0, +100] | +25 [0, +75] | +25 [0, +75] | +25 [0, +75] | 0 % |
Accuracy mirrors nostop (Qcap correct p1: R0 21 %, R1 83 %, R2 79 %, R5 79 %, R3 17 %; FH p0: H0 69 %, H1/H2 12 %, H5 6 %, H4 69 %).

## Against the frozen thresholds
- Positive control E_pc = 58 pp (>= 25 pp: P1 met). Rescue threshold max(E_pc/3, 7.7) = 19.4 pp.
- PASS (CI excludes 0, >= 19.4 pp): R1, R2, R5 at p0 and p1, and at p2 (subset); R1 at p3. R2/R5 at p3: -33 pp, CI touches 0 (n=6): not passed.
- FAIL: R3 at every point (|Delta| <= 17 pp, CIs include 0). Not shown null: R3 p0 rescues 3/24 with an interval to -29 pp; at p3 R3 carries 1/2 of R2's effect (P4 fails literally there).
- Harm (>= 7.7 pp, CI excludes 0): H1, H2, H5 pass at p0 and p1; H4 fails (0 pp at p0 and p1), but H4 changes the outcome on 6/16
  histories at p0 (3 each way), interval -31..+31 pp: one-shot effects are UNRESOLVED, not shown null.
- P2: R1@p1 keeps 67/58 of E_pc (met). Late restoration still rescues at p2 (subset -83 pp, n=6). At p3 (inside the loop) R1 rescues
  only 1/4 true QL histories (2/2 length-matched QO); QL interval includes 0. Fresh R0 branches rarely re-enter an exact 64-gram loop
  (loop_end 22 % at QL p2, 1/36 at QL p3) yet still cap, but loop incidence ROSE under R1 at QL p3 (1/36 -> 7/36, +16.7 [2.8, 30.6] pp):
  the attractor question is open. Screening closure within 1,024 tokens moved little (Qcap p2: R1 +12 [0, +26] pp, below threshold).
- P3 met (R2 ~ R1 everywhere: KV/conv computed under the quantised past carry little). P4 met (R3 < 1/3 of R2; R5 >= 1/2 of R2).
  P5 met (H2 >= 2/3 H1; H5 ~ H2). P6 FALSIFIED with the preregistered medians: QF p3 R0 -0.573 vs R1 -1.563 nats (own-history effect), FH p3 H1 -0.394 vs H0 -0.401;
  (means: -0.85 / -1.83, -0.71 / -0.76). Evidence about the original teacher-forced closing position only.
- Format: 195/197 finished Zebra full-cap rows have the required solution object (tasks99 parsed; exceptions exp1_rows.jsonl lines
  1058, 1223): DB7 shows little format loss here; the B2 format loss (E-0178/E-0183) needs its own histories (Exp 3).
- Exp 0 at scale: 192/192 twin pairs with equal generation hashes; stored-history reproduction medians over all pairs 20 tokens (DB7
  path) vs 316.5 (fp32 path) (21.5 / 822.5 were the long jobs only).

## Reading (after check c1: problem, accepted)
1. Sustained changes of the FUTURE writes' precision move nostop by 40-70 pp in both directions at p0/p1 (and at p2 in the subset);
   one-shot whole-state replacements (R3, H4) show no aggregate effect, but their intervals (to ~30 pp) and H4's 6/16 changed outcomes
   leave one-shot effects unresolved: future quantisation is the priority, accumulated error is not excluded.
2. R5 (keeping 1,024 tokens of past state error and KV/conv) rescues as much as R2 at p1; this does not establish that accumulated
   error is harmless (equivalence untested, interactions with the cache not tested).
3. Not a direct stop-signal suppression at the closing point (P6 falsified) and not a committed early path (late rescue works):
   continuing quantisation keeps the model from ever reaching a closing point.
4. So the state cost must price the per-write error as a PROCESS over the coming tokens (its rate and temporal structure in the GDN
   forward dynamics), not a snapshot error norm; a one-shot (or time-averaged snapshot) state-error term is ruled out as the cause.
Exp 2 (per prereg rule: state-only arms R2/R5/H2/H5 passed; binding from c1: the forced-KL sweep only NOMINATES a group, confirmed by a
paired free full-cap job at p1 with all-layer controls in the same job: rescue >= 19.44 pp and harm >= 7.7 pp, CIs excluding 0; if the
group fails while all-layer controls pass, distributed effects / layer interactions are tested before any head-level cost) localises the ongoing-quantisation effect by GDN layer (sustained per-layer
stop/start of quantisation) and then decomposes the per-write error in the located layers (nearest vs same-size decorrelated dither vs
lost-update restoration with an explicit mask; emulator validated against the deployed codec first).
