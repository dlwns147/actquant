# E-0188 plan v1 — which write-time-computable correction recovers the oracle future-read gain?

Question: E-0185 showed that the residual component in the future-read subspace carries 87-97 % of forced-window KL damage (oracle X), and E-0186 that this holds in Qwen GDN (X/F 0.85-0.88) and Mamba-2 (0.86). Write-time bases built from past or static reads fail (dKL/F 0.54 GDN; ~0 in E-0185 T). Can a write-time-computable correction recover most of the oracle gain, and at what bytes?

Inputs: ideas round i1 (ideas/i1/{decision,design,outside}/answer.md); literature scout process/consults/1222-0110-readsubspace-lit/answer.md (finding not published; nearest 2609.30950 diagonal observability Gramian for bit allocation; STEPQuant coordinatewise readout energy; public Mamba-2 note where projecting error along the CURRENT readout hurt ppl).

## What I take and why

Three mechanisms, each with its own cause and kill test. They are independent and all run in the same E-0185 forced-window harness, so stage 1 runs them at once (lab rule: independent conditions together).

H1 (decision angle, criterion not basis): the causal basis failed because the projector criterion has no cross term: V captures 0.93 read energy but true read-error reduction 0.135 (E-0186 pilot3_qwen_b7.json). The Bayes rank-8 correction under the full objective tr((E-D)^T Omega (E-D)) is QERA's D* = Omega_bar^{-1/2} SVD_8(Omega_bar^{1/2} E_t) (QERA 2410.06040, Thm 1), with Omega_bar a predicted future-read covariance (NNLS mix of past-64 query covariance, pooled calibration Omega, isotropic), fitted on calibration reads only.
H2 (design angle, value side): every GDN transition acts on the key side, so M_t = U^T S_t obeys an exact closed recurrence M_t = a M_{t-1}(I - b k k^T) + b (U^T v) k^T. If damage concentrates in a small stable value-side (output-sensitive) subspace U, an exact sidecar M (m = 4, 512 B per head at 8 bit) protects it with no read prediction at all.
H3 (outside angle, estimation): the corrupted historical read z_t = O^T A q is a noisy measurement of the clean read; a per-head LMMSE shrinkage c_hat = gamma_h z_t (projection theorem; subtractive-dither estimation, Rapp-Dawson-Goyal 1811.06856) may recover the correction without any basis.

Set aside: deferred commit (E-0187 covers it); rolling Gramian bit allocation (2609.30950 diagonal = prior, and E-0185 price tests failed); stochastic rounding (E-0186 swamping test failed); lookahead pseudo-queries (FBQ 2611.33679) until H1 shows whether a better Omega estimate matters (arm 2 vs 4 below).

## Stage 1 — forced-window replay (E-0185 harness, histories T 8 + S 8 held-out, calibration histories disjoint; energy gate as r46)

Arms (removal or correction applied every write; KL to EX; paired history bootstrap):
- Controls: HX (none), F (full residual removal), X (oracle top-8 orth), R (random equal energy).
- H1: V-orth (incumbent causal), top8(Omega_bar)-orth (estimate only), Cp-QERA (criterion only), Omega_bar-QERA (both), E-SVD (no Omega; rival), X-QERA (oracle bound). All rank 8, equal stored factors.
- H2: L_or (U from same-window value-side second moments of G = dKL/do), L_c (U from 16 calibration histories), L_w (U from top right-singular vectors of the head's o_proj block, gradient-free), L_rand. Rank m = 4 at matched residual energy share; implemented as exact sidecar recurrence (not post-hoc projection) and verified equal to projection in a smoke.
- H3: gamma_h frozen (fit on calibration), parallel-component oracle, perpendicular complement, pooled single gamma.
Readouts: dKL/F per stratum; true read-error reduction with cross terms; energy removed.

Frozen kill rules:
- H1 dead if Omega_bar-QERA <= E-SVD, or Omega_bar-QERA - V-orth CI contains 0, or Omega_bar-QERA < 0.5 X in either stratum.
- H2 dead if L_or - L_rand < 0.5 F in either stratum; not deployable if L_c and L_w both < 0.7 L_or.
- H3 dead if the parallel-component oracle < 0.5 F (upper CI below); not stationary if frozen gamma fails where parallel oracle passes.
Must also explain the public Mamba-2 result (projection along current readout hurt): include a 'current-read projection' arm (B = current q only) to see if it hurts here too.

Cost: ~16 histories x arms; ~0.3 GPU-h per job on L40S; about 6-8 GPU-h. gs14 first, Slurm RTXPro6000 if needed.

## Stage 2 (only for a surviving write-time arm)

Equal-byte funded plan at 6,997,856 B (bytes from HX1017's allocator as E-0187 D4F), forced window then free generation on fresh MATH + Zebra vs HX1017+quad, with GGA+PW, STEP, PACE controls. Latency: Triton screen, then packed peak bytes, ops and comparative tok/s for any claim.

Budget: 24 GPU-h.
