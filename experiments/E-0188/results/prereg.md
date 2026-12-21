# E-0188 stage-1 pre-registration (plan v1 + review v1; frozen before any GPU output of E-0188; code sha256 in results/prereg_code.sha256)

Question: which write-time-computable correction recovers the oracle future-read gain (E-0185 X/F 0.87-0.97) on Qwen3.5-4B GDN state under
HX1017 + quad (AWQ W4, KIVI K3 g128, PW-S8), forced window?

## Engine facts (checked 12-22, codeq/gdn126s.py; log.md)
a = exp(g[r*H+h]), beta = b[r*H+h]: per-head scalars per token (l.236). State tile [K rows, V cols]; read o = sum_K st q (l.283/289) and the
erase om = a (x - beta k (k^T x)) (l.296) / write k delta^T (l.287-293) act on the ROWS = key side; value-column blocks are independent
(l.276 loop). All 768 heads of HX1017 are quantised (widths 2/3/4/6/8: 421/163/98/68/18), none 16/32-bit.

## Histories
Eval (held out, = r46/r54): T c001-c008, S d2008-d2053; t_b 1024, W 256 writes, forced along the history; KL(EX || row) per step, EX = stopq@all at t_b.
Calibration (disjoint, never scored): T c010 c011 c013 c014 c017 c018 c019 c020 c021, S d2058 d2062 d2063 d2098 d2108 d2113 d2118 (16).
L_c only: the 16 E-0185 Exp-0 histories (sens185 Fisher, C prompts, disjoint).

## Calibration constants (frozen into cal/consts.pt before the eval jobs; sha in consts.pt.json)
- Omega_bar = w0 Cp/tr + w1 Opool/tr + w2 I/K per (layer, head); Cp = past-64 query covariance (incl. q_n, from the R0 record as E-0185 V);
  Opool = pooled trace-normalised oracle Omega of the calibration writes; w = NNLS of the Frobenius fit to tracenorm(Omega_n), leave-one-history-out
  pool during the fit (cal_omega188, every 4th window write).
- s_V = sum <GE, G V V^T E> / sum ||G V V^T E||^2 over all CAL writes and heads (aggregated signed cross terms; review v1 item 1). Global scalar.
- gamma_h = sum z.c / sum |z|^2 per head over CAL window reads; gamma_pool pooled.
- L_c = top-4 eigvecs of the pooled value-side Fisher (Exp-0 histories); L_w = top-4 right singular vectors of the head's out_proj block (plan
  definition, norm weight not folded; overlap with the norm-weighted variant reported). L_or = top-4 of the same-window Fisher of the eval
  history itself (sens188; oracle).

## Rows (per eval history, one job, 33 rows)
R0 (deployed), EX, and:
- NATIVE rank-8 set (no energy cap; D-channel, every window write): F; Xn (oracle top-8 orth); Rn (random rank-8 orth); Vn (causal V orth,
  uncapped); Vs (s_V Vn); OBn (top-8 of Omega_bar, orth); CpQ (QERA, Omega = Cp); ObQ (QERA, Omega_bar); ES (QERA, I = SVD_8(E));
  XQ (QERA, oracle Omega); CR (rank-1 projection along the current query q_n; local timing control). QERA = Omega'^-1/2-free Cholesky form
  D = L^-T SVD_8(L^T E), Omega' = Omega + 1e-6 tr/K I; stored factors K x 8 + 8 x V (= an orth rank-8 correction).
- MATCHED-energy attribution set (r46 rule; separate comparison, QERA optimality NOT claimed here): mX, mR, mV, mOB, mES (ordered bases,
  hook185.matched_removal), mObQ (ObQ scaled down to the target); one per-head target per write shared by the six rows = min over rows of
  (8/128 ||E_row||^2, energy each basis X, R, V, OB, ES(row) can remove from that row's E).
- H2 value side: matched projections Lor, Lc, Lw, Lrand (E U U^T, m = 4, shared target rule with rho = 4/128 over the four bases);
  sidecars (read-time, state untouched): SCor, SCc, SCw = IDEAL fp32 M = S U (init S_eff U at t0; M <- A M + beta k (U^T v)^T; o += U(M^T q - U^T o));
  SC8or, SC8c, SC8w = REALISABLE: M stored int8 with one fp16 scale per column after each update (K m + 2 m = 520 B per head). Only the ideal
  sidecar is called exact.
- H3 (read-time only, before the output norm, state writes unchanged): H3g (gamma_h z), H3pool (gamma_pool z), H3par (parallel component of
  c on z: oracle squared-error bound only, not a KL bound), H3perp (c - par); z = (A_t O_{t-1})^T q (codec base, no PW, no current write),
  c = (A_t D^F_{t-1})^T q (unapplied full-removal shadow). Deployment decision on H3g's measured KL.

## Readouts
dKL(arm) = KL(R0) - KL(arm), window mean, paired history bootstrap (10,000) per stratum; dKL/F (ratio of means); removed share rem/e2; TRUE
read-error reduction 1 - sum ||G(E - dE)||^2 / sum ||G E||^2 (64 recorded future reads, cross terms included); read share of removed (no cross
term, for E-0185 comparison); sidecar mismatch vs post-hoc projection with the shadow (diagnostic: PW fp8 rounding the codec residual lacks).

## Frozen decisions (per stratum; a rule that fails in EITHER stratum fails)
- Validity: F adequate (dKL(F) CI lo > 0); energy gates: mX, mV, mOB, mES, mObQ removed energy within 5 % of mR; Lor, Lc, Lw within 5 % of Lrand
  (a failed gate withholds that set's directional reading).
- H1 dead if mean(ObQ - ES) <= 0, or the CI of ObQ - Vn has lo <= 0, or mean dKL(ObQ) < 0.5 mean dKL(Xn) (native set).
- Review decision rule: ObQ - Vs CI contains 0 in both strata -> "scaling matches QERA" -> fund scaling first; ObQ - Vs CI lo > 0 -> QERA wins ->
  weighted criterion; both ObQ and Vs fail H1-type tests while Xn succeeds -> H2 / H3 priority.
- H2 dead if mean(Lor - Lrand) < 0.5 mean dKL(F); not deployable if mean dKL(Lc) < 0.7 mean dKL(Lor) AND mean dKL(Lw) < 0.7 mean dKL(Lor).
  Realisable sidecar for basis b iff mean dKL(SC8b) >= 0.8 mean dKL(SCb); only a basis that is deployable and realisable goes to stage 2.
- H3 dead if the bootstrap upper bound of dKL(H3par)/dKL(F) < 0.5; not stationary if H3par/F >= 0.5 but H3g/F < 0.5; head specificity from H3g - H3pool.
- CR: harmful if its dKL CI hi < 0 (reported; no decision; does not by itself explain the public Mamba-2 ppl note).
Predictions (mine, before data): F and Xn reproduce E-0185 (Xn/F ~0.9); Vn ~0 or negative (uncapped V hurt in E-0186); Vs > Vn; ObQ between Vn and
Xn, ObQ - ES > 0 uncertain; H2: Lor - Lrand > 0 but < 0.5 F (value-side Fisher concentration 0.33 top-4 is moderate); H3par/F < 0.5 (H3 dead).

## Launch order (coordinator runs each with lab.py run; gs14 L40S GPUs free at launch)
1 calibration GPU: cal_0, cal_1 (CAL rows, 8 histories each) + sens188 (L_or, 16 eval histories); CPU already done: lc.npz, lw.pt, omega.pt.
2 mkconsts188 (CPU) -> cal/consts.pt (sha logged).  3 smoke (c001, 64 writes, all 33 rows; not scored).  4 stage 1: 16 jobs (33 rows each).
Budget: calibration ~1 GPU-h, smoke ~0.2, stage 1 ~16 x 0.35 = 5.6 GPU-h; total <= 8 of 24.
