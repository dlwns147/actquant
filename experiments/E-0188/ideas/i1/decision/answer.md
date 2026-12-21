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
