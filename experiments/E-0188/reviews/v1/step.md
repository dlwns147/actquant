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


## Ideas round i1 (blind authors' answers)

### decision
# E-0188: how to choose the write-time correction, judged by true read error rather than captured read energy

## 1. Evidence

**Ours**
- **Correction design.** At every write, the E-0185 removal subtracts the orthogonal projection of the residual E_t onto a rank-8 basis in K-space, P_B·E_t. The oracle basis X is the top-8 eigenvectors of Ω_t = Σ_{s=t+1..t+64} g_s g_sᵀ, built from future transported reads. The causal basis V is the top-8 eigenvectors of the last 64 queries (`E-0185/results/prereg.md:66-71`).
- **How bases were judged.** Every write-time basis was judged by the read energy it captures, tr(P_B Ω)/tr(Ω) (`E-0185/code/stab185.py:36`), or by `read_frac` = Σ‖dEᵀg‖²/Σ‖Eᵀg‖² (`prereg.md:74`). Neither quantity contains the cross term 2·tr(Eᵀ P_B Ω (I−P_B) E).
- **The measures disagree on V.**
  - E-0185 T window: `read_frac` V = 0.926 against X = 0.798, yet dKL(V_W) = −0.0012 [−0.004, 0.002] against X_W 0.0178 and F_W 0.0205 (`E-0185/results/exp1.json:99-145, 1257-1275`).
  - S window: V/X = −0.50 (`exp1.json:1328`).
  - E-0186 Qwen pilot: for V, `read_share_of_removed` = 1.13 but the true `read_error_reduction` = 0.135. For X the two are equal (0.770 = 0.770), as they must be for an eigenbasis of Ω. dKL/F is 0.54 for V and 0.88 for X (`E-0186/results/pilot3_qwen_b7.json:100-105, 128-155`).
- **Under the old measure, causal bases look close to the oracle.** Captured read energy over the oracle's is 0.86 for V, and 0.87–0.90 for the pooled static-Ω basis (`stab2.json:68-73`; `stab.json:80-84, 260-264`). The E-weighted true read-error reduction was never computed for any static or EMA basis.
- **Headroom.** Exact state beats HX1017+quad by +8.3 pp [4.0, 12.6] pooled. Full error feedback costs 12.6 MB (`facts.md:12-13`).

**Published**
- **QERA** ([arXiv 2410.06040](https://arxiv.org/html/2410.06040v2), §3.1–3.2, Thm 1, Eqs. 9–12) chooses a low-rank correction to minimise output error, E‖x(W̃ + C_k − W)‖². The solution is C_k = R_XX^{−1/2}·SVD_k(R_XX^{1/2}(W − W̃)). It shows that the SVD of the bare error (ZeroQuant-V2) is the wrong criterion. QERA works on weights with a static calibration covariance.
- **SQuat** ([arXiv 2503.24358](https://arxiv.org/html/2503.24358), §3.2–3.3) uses SVD of prompt queries and a soft penalty λ‖Q̂(k̂ − k)‖². It corresponds to our prompt-q basis, which reaches 0.77–0.81 of the oracle (`stab2.json:86-121`).
- **Joint KV+State** ([arXiv 2611.38968](https://arxiv.org/abs/2611.38968), abstract) needs full error feedback for 6–8-bit state on Qwen3.5. It gives no subspace rule.

## 2. Gap

**Source:** our own observation, which the published account (capture the read subspace, then project) does not explain. A basis that captures more future read energy than the oracle (V, 0.93 vs 0.80) removes almost none of the damage.

**Why the evidence leaves it open:** every causal or static basis tried so far was ranked by a quantity with no cross term. So we do not know whether the failure lies in the estimate of Ω or in the criterion that turns an estimate into a correction.

**Gain:**
- Accuracy at the cap: unknown, bounded by +8.3 pp × (share of full feedback recovered). The cap-level effect of full error feedback is itself unmeasured (`exp1.json:1290-1292`, G2 not passed).
- Cheapest scorer: forced-window dKL, CI half-width about 0.003 on F ≈ 0.02, so about ±15 % of F (`exp1.json:15-20`).
- Measured span: 0.54 → 0.88 of F between causal and oracle (E-0186).

## 3. Hypothesis

**Mine.** The current choice applies the top-8 projector of a point estimate Ω̂. That decision is wrong in two ways:
- **It ignores E.** It removes E's component in the subspace whether or not that component is read error. When true reads straddle the subspace and its complement, the removal exposes error that had been cancelling (V: 1.13 counted, 0.135 real).
- **It is not the Bayes decision under estimation error.** The true objective tr((E−D)ᵀΩ(E−D)) is linear in Ω. So its expectation under uncertainty in Ω depends only on Ω̄ = E[Ω | past], and the rank-8 D that maximises expected reduction is the QERA solution:

  D* = Ω̄^{−1/2} · SVD₈(Ω̄^{1/2} E_t).

  By that optimality, the expected true reduction of D* is at least that of any projector from the same information, including top-8(Ω̂).

E_t is known exactly at write time, so only Ω̄ has to be predicted.

**Rival.** Future transported reads in GDN are genuinely unpredictable from the past: the delta-rule erase depends on future keys (`facts.md:15`). Then Ω̄ is nearly isotropic in the part that matters, and any E-aware rule collapses to the SVD of E itself.

**Cheapest test.** E-0186 forced-row harness: 1 GPU, about 4 min per history (`pilot3_qwen_b7.json:279-283`), with at least 8 T histories. All arms at rank 8 with equal stored factors. Readouts: true read-error reduction over the next 64 reads, with cross terms, and dKL/F. The arms form a 2×2 of estimate × criterion, plus single-factor cells and controls:

| # | Arm | What changes |
|---|-----|--------------|
| 1 | V-orth | Incumbent causal |
| 2 | top8(Ω̄)-orth | Estimate only |
| 3 | Cp-QERA | Criterion only (Ω̂ = past-64 q covariance) |
| 4 | Ω̄-QERA | Both: the proposal |
| 5 | E-SVD | No Ω; the rival's prediction |
| 6 | X-orth | Oracle |
| 7 | X-QERA | Oracle upper bound |
| 8 | F, R | Full feedback; random |

**Ω̄** is the posterior-mean predictor: a nonnegative least-squares combination of the past-64 query covariance, the pooled Ω from calibration histories (cross-window, as `static_g_cross`), and tr/128·I. It is fitted once on calibration reads by regressing onto the realised trace-normalised Ω_t. It uses reads only, with no benchmark data and no hand-set constants.

**The result that kills mine:** arm 4 ≤ arm 5, or arm 4 − arm 1 with a CI containing 0.

## 4. Idea: the Bayes, read-error-weighted choice of the rank-8 correction

**What the existing method gets wrong:**
- **Wrong choice.** The causal codec stores Bᵀ E with B = top8(past q). On the E-0186 histories its own criterion scores V (1.13 counted) above X (0.77), and it removes V. The true reduction is 0.135, with dKL/F 0.54 against 0.88.
- **Right choice.** Under the full objective, the same information yields directions of Ω̄^{1/2}E: where predicted read error, not read energy, is largest. For X the criterion gives 0.77 and the truth gives 0.77. The rule also prices V's cross term in expectation instead of dropping it.

**Rule (per head, per write, every step):**
1. Compute E_t = decode(Q(S_t)) − S_t.
2. Form M = Ω̄_t^{1/2} E_t.
3. Take U₈Σ₈W₈ᵀ, the rank-8 SVD of M, from 2–3 warm-started subspace iterations.
4. Store the factors U = Ω̄^{−1/2}U₈Σ₈ and W₈ (K×8 and V×8, fp8). Reads use q(Ŝ − UW₈ᵀ).

Because Ω̄ = αC_p + βΩ_pool + γI, its square root comes from the 64×64 Gram matrix of the past queries plus a precomputed Ω_pool factor.

**Cost.** Bytes are the same as any rank-8 stored correction: 2 KB per head. On all 768 heads that is 1.57 MB, which must be funded inside 6,997,856 B by the allocator, as E-0187 does. Compute is about 4–6 MFLOP per head per token. On all heads that is probably incompatible with 6,000 tok/s; measure tok/s first on the heads it is funded for.

**Predicted scores:**
- Incumbent causal: dKL/F 0.54 (E-0186) and ~0 (E-0185).
- Oracle: 0.88–0.97.
- Ω̄-QERA: unknown; measure arms 1–7 first. Only the oracle arm has a bound: X-QERA ≥ 0.77 true reduction (optimality; uncapped-rank X = 0.88, `pilot3_qwen_b7.json:164-167`).

**Retired if:** arm 4 < 0.5 × arm 6 in dKL, which is E-0185's own causal-adequacy line (`prereg.md:89`), or arm 4 ≤ arm 5.

**Simplest control** that would give the same gain if the cause were wrong: arm 5 (E-SVD), plus arm 2, which changes the estimate alone.

**Nearest published method:** QERA (link above) decides the same thing, a rank-k correction from SVD(R^{1/2}E). Difference: R is a static activation covariance for weights, whereas here it is a per-write posterior mean of the future transported-read covariance of a recurring state, re-solved every step.

**Relation to `tried.md`:** the E-0185 static, EMA and prompt bases all kept the orthogonal top-8 criterion. What is new is the criterion (E-aware, Bayes under uncertainty in Ω), not the basis source.

Sources:
- [QERA, arXiv 2410.06040](https://arxiv.org/html/2410.06040v2)
- [SQuat, arXiv 2503.24358](https://arxiv.org/html/2503.24358)
- [Joint KV+State, arXiv 2611.38968](https://arxiv.org/abs/2611.38968)


### design
# E-0188 design angle: protect the value side of the state, not a predicted read subspace

**Result in one line:** the gain is not yet measured, so this stops at one measurement (a value-side removal arm on the E-0185 histories) and one conditional idea that follows from it.

## 1. Evidence

**Published** (PDF bodies of 2611.38968 and 2610.39931 were not machine-readable; those two are cited from their abstract pages only):
- **Gated DeltaNet** ([2412.06464](https://arxiv.org/html/2412.06464) §3.1 Eq. 10): S_t = S_{t-1}·α_t(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ, with S ∈ R^{d_v×d_k}. Every transition acts on the key (right) side. §3.4: the output passes "normalization and gating before applying output projection". The page does not state that α, β are per-head scalars; the notation suggests it.
- **GGA+PW** ([2610.39931](https://arxiv.org/abs/2610.39931), abstract): one width per head; recent writes kept as FP8 pairs and merged into the low-bit state on leaving the window.
- **STEPQuant** ([2609.38169](https://arxiv.org/abs/2609.38169), abstract): precision by error magnitude and memory lifetime; key-row and value-column scales in the native basis; Qwen3.8-27B and Kimi-Linear-48B, 6 and 4 bit.
- **Joint KV+State** ([2611.38968](https://arxiv.org/abs/2611.38968), abstract): 8-bit state drops GSM8K 0.600 to 0.345 "unless error feedback is used". The residual is fed back whole, with no direction selected.
- **SQuat** ([2503.24358](https://arxiv.org/abs/2503.24358v2), abstract): key error kept orthogonal to a subspace built from query tensors. This is a read-side basis.
- **KVTC** ([2511.01815](https://arxiv.org/abs/2511.01815), abstract): PCA basis from a brief calibration, adaptive quantization of coefficients, on the write-once KV cache.

**Ours:**
- Oracle read-side removal (rank 8, 3.2 % of residual energy) carries 87 % (T) and 97 % (S) of forced-window KL damage (`finding_exp1.md:14-15, 57`).
- Removal must happen at every write (`finding_exp1.md:31`).
- The causal query basis V shows read_frac 0.93 yet dKL −0.0012; X shows read_frac 0.80 and dKL +0.0178 (`finding_exp1.md:19, 51`).
- Read-energy capture of causal and static bases is 0.82-0.87 of oracle (`stab.json` capture_over_oracle).
- Every read-side price misranks the E-0184 exchanges; only the Fisher price gets W+ < Wc and the donor order right (`finding_exp1.md:109-110`).
- The value-side gradient factor G is stable: split-half 0.945 direction, 0.977 norm (`finding_exp1.md:83`).
- Headroom, exact state vs HX1017+quad: +8.3 pp [4.0, 12.6] pooled (`facts.md:12`).

## 2. Gap

**Closed quantity.** Every method in the question and every failed basis here (causal, static, r = Aq, prompt-query, EMA) chooses the same thing: which key-side directions of the write residual to protect, fixed before the reads that consume them. Deferral does not escape this. A committed base is always first read by a query later than any query known at commit; deferral only lowers the injection count (E-0187's subject).

**Open question.** Is the damage of the read error E·r concentrated in a small, stable subspace of the value side (the output space of the head)? If so, protection needs no read prediction at all.

**Why it is open.** All E-0185 arms project E on the right. No arm projected on the left. The one value-side quantity on record (G) was used only as a scalar head price.

**Gain.** Upper bound is the headroom, +8.3 pp pooled (Zebra +13.3, MATH +4.5 n.s.). In the cheapest scorer, F = 0.0205 nats/step with CI half-width about 0.003 (n = 40) and E-0187's pass margin 0.004. The value-side share of F is unknown.

## 3. Hypothesis

**Mine.** Window KL ≈ ½ Σ_t (E r_t)ᵀ F_h (E r_t), where F_h is the head's output-space Fisher. F_h has a few dominant eigenvectors U_h that are stable over time. Removing U_h U_hᵀ E at every write, with rank m = 4 (about 4/128 = 3.1 % of residual energy, matched to X), recovers most of F.

**Support.** V removes read-error energy without removing damage, so energy along reads is not the damaging quantity. The only price with a value-side factor is the only one with the right exchange order. G's direction is reproducible.

**Rival (the record's reading).** Damage is fixed by the read subspace and is isotropic in value space. Left rank-4 removal then gives its energy share, about 3 % of F, indistinguishable from arm R (−0.0013).

**Cheapest test.** Same E-0185 harness, histories (T 40, S 15) and energy gate. Four new arms, removal at every write:
- **L_or:** U from G second moments on the same window.
- **L_c:** U from the 16 Exp-0 calibration histories (static, deployable).
- **L_w:** U from weights only: top right-singular vectors of the head's block of the output projection (gradient-free, respects G-52).
- **L_rand:** random orthonormal rank 4.

Read out dKL against F, X, R. Roughly the size of E-0187 stage 1 (about 0.3 GPU-h per job).

**Kills mine:** L_or − L_rand below 0.5·F in either stratum. **Kills deployability:** L_c and L_w both below 0.7·L_or.

## 4. Idea (only if L_c or L_w passes): exact value-side side-state

**Wrong decision today.** HX1017 gives all 128 value rows of a head one width, and read-subspace remedies must guess r.

**Rule.** For head h with fixed orthonormal U ∈ R^{128×m}, store M_t = Uᵀ S_t (m×128) beside the coarse codes. Because every transition in Eq. 10 acts on the right, M obeys a closed recurrence:

M_t = α_t M_{t-1}(I − β_t k_t k_tᵀ) + β_t (Uᵀv_t) k_tᵀ

It never reads the quantized state, so no rounding error enters or accumulates in those directions. A right-side sidecar S·X lacks this property, since its update needs S·k outside X.

**Read.** o = S̃ r + U (M r − Uᵀ S̃ r). U is static, so nothing is predicted.

**Assumption to check in the engine.** α and β are scalars per head. If the deployed erase is computed from the decoded state, M uses the same α, β, k.

**Concrete case.** A 2-bit head in layers 10-14 (group G2, where X − R is largest at 0.0091; `finding_exp1.md:35`):
- HX1017: 128 rows × 128 × 2 b = 4,096 B, all rows re-rounded every step.
- Mine: the same 4,096 B plus M at m = 4, 8-bit rows = 512 B. The +12.5 % for that head is paid by HX1017's own allocator on the other heads, as E-0187 D4F did, to land on 6,997,856 B.
- The four most output-sensitive directions carry about 1/64 of the 2-bit step error; HX1017 leaves them at full 2-bit error.

**Cost.**
- Bytes: 512 B per equipped head; which heads are equipped is decided by the same allocator.
- Run time: about 4·m·128 = 2,048 multiplies per head per token, against at least 32,768 for the main update and read (about 6 %).
- No per-step basis work. tok/s must be reported beside the unchanged codec (G-97).

**Predicted score.**
- Incumbent: MATH 77.8, Zebra 85.9 (E-0173 line in `tried.md`).
- Mine: unknown; measure L_c/F first. Stage 1 must clear +0.004 nats/step in both strata. A free-generation forecast is headroom × measured L_c/F, not stated before that number exists.

**Retired by:** the equal-byte funded arm minus HX below 0.004 nats/step in either stratum.

**Control if my cause is wrong:** the same sidecar with a random U at the same bytes and funding. If it matches, the gain is extra bits, not direction.

**Nearest published.** KVTC decides a transform basis by the variance of a write-once cache and quantizes all coefficients. Here the basis is chosen by downstream sensitivity on a recurrent state, and the protected coefficients follow their own exact recurrence instead of being re-quantized.

**Relation to `tried.md`.** G-0172 (fixed key basis + ring) projected on the key side and replaced the state; this projects on the value side and adds to it. GGA Eq. 8 and the failed Fisher price use the gradient as a scalar per head; here it only picks directions inside a head, and L_w needs no gradient.

Sources:
- [Gated Delta Networks, 2412.06464](https://arxiv.org/html/2412.06464)
- [GGA+PW, 2610.39931](https://arxiv.org/abs/2610.39931)
- [STEPQuant, 2609.38169](https://arxiv.org/abs/2609.38169)
- [Joint KV-Cache and Recurrent-State Quantization, 2611.38968](https://arxiv.org/abs/2611.38968)
- [SQuat, 2503.24358](https://arxiv.org/abs/2503.24358v2)
- [KVTC, 2511.01815](https://arxiv.org/abs/2511.01815)


### outside
## Evidence

**Closed quantity:** the write-time choice of which key-space directions to protect against future reads. Changing the predictor, ranking or construction of that basis remains inside the existing decision.

Huang et al. retain recent pure writes separately and quantize historical state. On Qwen3.5-4B/9B, GGA+PW-S8 achieves 69.83%/78.63% seven-task averages ([GGA+PW, abstract](https://arxiv.org/abs/2610.39931)). Wang et al. explicitly protect a query-derived subspace during key quantization ([SQuat, abstract](https://arxiv.org/abs/2503.24358)).

Our deployed HX1017+quad uses 6,997,856 state bytes. Removing residual components along eight future-read directions recovers 87–97% of forced-window damage, despite touching 3.2% of residual energy. Past-read protection reaches 0.82 against 0.95 oracle recovery. Repeated intervention is necessary (`facts.md:3–10`).

Crucially, E-0185 implements its oracle through an external additive correction to the read, leaving the codec's re-encoding unchanged (`experiments/E-0185/results/prereg.md:10–15`). This permits a different question about the information available when the read actually occurs.

## Gap

**How much of the damaging accumulated read error is predictable from the corrupted historical read itself, once the current query and erase operation are known?**

The oracle establishes that correcting particular read outputs helps. Its construction retains the original residual externally. Neither the oracle nor the causal-basis experiments establish how much correction can be inferred from ordinary decoder observables without retaining that residual (`facts.md:6–13`).

The distinction matters because accurate read-direction prediction could be unnecessary if the corruption has a predictable component in value space.

Measured exact-state headroom on 350 development items is 79.71% → 88.00%, or **+8.29 pp [4.00, 12.57]**, including ZebraLogic +13.33 pp and MATH +4.50 pp. This is an empirical reference for recoverable damage, not a mathematical ceiling (`experiments/E-0185/results/dev_verdict.json:1–88`).

The cheaper forced-window comparison on eight T histories gives oracle-minus-causal KL recovery 0.00886 [0.00599, 0.01157]. The zero-intervention comparison is −0.00015 [−0.00130, 0.00098] (`experiments/E-0185/results/foldm.json:42–47,78–83`). Recoverable accuracy and scorer noise for the proposed measurement are unknown.

## Hypothesis

**Cause.** Repeated dithered storage makes the historical read a noisy measurement of its clean counterpart. Some accumulated corruption should therefore point along the observed historical read, even when individual storage errors have zero mean.

The outside mechanism is linear minimum-square estimation. The [MIT projection theorem, §2.5](https://ocw.mit.edu/courses/6-241j-dynamic-systems-and-control-spring-2011/996025f6db0d90b00f11c44fc49b85f9_MIT6_241JS11_textbook.pdf#page=16) characterizes the optimal estimate by orthogonality of its remaining error to the observation. Rapp, Dawson and Goyal demonstrate that explicitly estimating from subtractively dithered observations improves reconstruction over conventional estimators under their Gaussian measurement model ([abstract](https://arxiv.org/abs/1811.06856)). Their observation model requires testing here.

For head \(h\), define the observable historical contribution and oracle correction at step \(t\) by

\[
z_t=O_{t-1}^{\top}A_tq_t,\qquad
c_t=D_{t-1}^{\top}A_tq_t,
\]

using E-0185's full-removal shadow \(D\). Exclude PW contributions and the current pure write from \(z_t\).

For any finite second moments with positive denominator, the best scalar estimate of \(c_t\) from \(z_t\) is

\[
\widehat c_t=\gamma_h z_t,\qquad
\gamma_h=\frac{\mathbb E[z_t^\top c_t]}
{\mathbb E[\|z_t\|^2]}.
\]

Expanding the squared estimation error gives the formula and a reduction of \((\mathbb E[z^\top c])^2/\mathbb E\|z\|^2\). If \(z=s+n,\ c=-n\), and clean signal and noise are orthogonal in expectation, then \(\gamma_h<0\) whenever noise has positive energy. This prediction requires no future-read basis.

**Strongest rival.** The consequential corruption changes the direction of the historical value vector. Its component parallel to the observation is negligible or behaviorally harmless. The oracle succeeds by restoring information unavailable from the observed vector. Prior replay error already failed to predict deployed accuracy for stochastic rounding (`tried.md:40`).

## Cheapest discriminating measurement

1. Reuse the E-0185 calibration split and forced-window definitions (`experiments/E-0185/results/prereg.md:18–20,76–80`). Record \(z_t,c_t\) for every quantized head using the existing full-removal shadow. Fit one \(\gamma_h\) per head by the ratio of summed inner products above. Freeze before testing.
2. On disjoint T and S histories, compare unchanged HX1017, full correction, the frozen estimate, and an offline oracle retaining only the component of \(c_t\) parallel to \(z_t\), defined as zero when \(z_t=0\). Include the complementary perpendicular component and a single pooled coefficient as controls. Apply corrections every step before output normalization, leaving state writes unchanged.
3. Report held-out correction energy explained and paired E-0185 forced-window recovery relative to full correction, separately for T and S. Bootstrap whole histories. Use KL solely for this existing mechanism diagnostic (`CHARTER.md:54,58`).

**Kill result.** If even the parallel-component oracle recovers less than half the full gain with its upper confidence bound below half, discard scalar read estimation as an explanation for most of the oracle gain. If the parallel oracle succeeds but frozen coefficients fail, discard the stationary per-head explanation. If pooling matches per-head estimation, discard head specificity.

The observable correction would require at most 98,304 additional scalar multiplies per token and 1,536 bytes of shared FP16 coefficients, assuming the historical contribution is separately available. Separating that contribution in the packed kernel, measured peak memory and throughput remain unverified (`facts.md:3`; `CHARTER.md:22–27`).

**Stop at measurement.** No cited record contains the required signed read-error moments or a concrete head where the estimated correction differs beneficially from the incumbent. Consequently, a deployable remedy and its predicted accuracy are premature (`gap.md:14–18,31–34`).
