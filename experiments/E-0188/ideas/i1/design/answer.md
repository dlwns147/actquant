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
