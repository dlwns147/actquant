**Answer for E-0187: deferred commit inside the existing PW-S8 bytes (outside angle)**

The question's bf16 buffer should lose to width at equal bytes. The same idea with the buffer stored in FP8, in the bytes PW-S8 already reserves, should beat it. Nothing has been run; every number below is either measured in our records or derived from a cited model.

**Quantity every attempt chooses (closed to this angle):** the per-head state width. What is still open is when the state is re-encoded and in what precision the pending writes wait.

## 1. Evidence

- **What the incumbent does.** HX1017 + quad + PW-S8 is 6,997,856 B (`E-0185/results/finding_exp1.md:3`). In the published PW ([arXiv 2610.39931 §4.3, Eqs. 16–19](https://arxiv.org/html/2610.39931v1)), the old state is propagated, the oldest of m=8 FP8 branches is folded in, and the result is re-quantized: "The old state is updated and quantized at every step." Each branch costs d_k+d_v+8 = 264 B, which is about 1.03 bit/value at m=8 (B.5, Eq. 26, `knowledge/literature/2610.39931.md:15`).
- **Where the damage sits (E-0185).** Removing the residual of each quad re-encode, at every write of a 256-write window, takes back almost all of the KL to the exact state. Arm F gives dKL 0.0205 [0.0176, 0.0239] against an R0 level of 0.0211. Removing it once is not enough: X_W − X_1 = +0.0183 (`finding_exp1.md:14,31`, and correction 3 at :140).
- **Headroom.** The exact-state arm EE beats HX by +8.3 pp [4.0, 12.6] on 350 MATH+Zebra items (`E-0185/results/dev_verdict.json:84-91`). No state codec can gain more than this.
- **Decay of the heads.** 272 heads have a < 0.9, 189 have 0.9–0.99, 110 have 0.99–0.999 and 197 have a ≥ 0.999 (`E-0141/results/probes/p1.md:62-65`).
- **Outside source: mixed-precision summation.** [Hallman & Ipsen, arXiv 2203.15928](https://ar5iv.labs.arxiv.org/html/2203.15928):
  - Thm 5.2: the probabilistic error is bounded by √(2 ln(2/δ)) · √(Σ_k u_k² s_k²), where s_k is each rounded intermediate and u_k its precision.
  - Remark 5.4: "the aim should be to minimize the absolute values of the intermediate quantities [times their precision]."
  - The blocked/FABsum family ([Blanchard, Higham, Mary 2020](https://epubs.siam.org/doi/pdf/10.1137/19M1257780); I saw it only through search snippets, the PDF did not open) cuts the error constant roughly n/b times by rounding the large accumulator only once per block.

## 2. Gap

Every published state codec (PW, GGA, STEP, Weyl) rounds the largest quantity, the whole state S at precision u_state, once per token. In the Thm 5.2 sum that is N terms of u_state²‖S‖². The pending writes are small and are rounded only once.

The open question is whether the per-step re-rounding count, rather than the width, carries the HX→EE gap. If it does, a commit schedule recovers part of the +8.3 pp at zero extra bytes. E-0185 shows the damage comes from per-write residuals, but it never varied the number of re-encodes.

- Upper bound: +8.3 pp, from the EE arm.
- Cheapest scorer: E-0185's window dKL, with CI half-width about ±0.003 on 40 histories.

## 3. Hypothesis

**The derivation.** Under subtractive (quad) dither, each re-encode error is independent of the state, which is the independence assumption of the summation model. Commit every p steps, keep the writes in between exact, and average the read over the commit phase. The read error variance then becomes Δ²/(p(1−a²)) instead of Δ²/(1−a²): a factor of p, for any decay a.

**Cost per head (128×128 state, 16,384 values; p = 8).**

| Buffer | Bytes per step | Width it costs | Variance factor bought | Same bytes spent on width |
|---|---|---|---|---|
| bf16 k, v, a, b (the question's design) | 516 B | +2.0 b | 8× | 4^2 = 16× |
| FP8 log in the PW-S8 slot (proposed) | 264 B, already paid | +0 b | 8× | — |

So the question as posed predicts no. The FP8 log predicts about +1.5 bit-equivalent, since 4^1.5 = 8.

**Prediction.** At fixed HX1017 widths, KL(EX‖arm) in the T window falls about p-fold.

| p | dKL vs R0 (0.0211 × (1 − 1/p)) |
|---|---|
| 2 | ≈0.0105 |
| 4 | ≈0.016 |
| 8 | ≈0.018 |

**Rival explanation.** Static content error: damage comes from content rounded coarsely once and then read many times. Then the number of re-encodes does not matter and the gain is about 1×.

**Cheapest test.** Replay the 40 capped T histories with E-0185's readout (one GPU job on existing code paths). Arms: p ∈ {1, 2, 4, 8}, with the FP8 log at fixed widths.

**What kills the hypothesis.** If dKL(p=8) < 0.0105 (less than a 2× variance cut, against a predicted 8×), the hypothesis is dead.

## 4. Idea: deferred-commit log in the PW-S8 bytes (FABsum rule)

**Decision the incumbent gets wrong.** PW re-quantizes the old state at every step (p = 1) and stores propagated branches p_{j,t} = A_t p_{j,t−1}. Those branches are also re-rounded each step.

**Rule.**
- Store each write unpropagated: k_j in FP8, v_j in FP8, plus fp16 scales and fp16 a_j, β_j. That is 128+128+4+4 = 264 B, the same as a PW branch, because fp16 scales replace FP32 and free the 4 B needed for a_j and β_j.
- **Read:** propagate the query backwards, q̃ = A_{t0+1}ᵀ⋯A_tᵀ q, where A_j = a_j(I − β_j k_j k_jᵀ). Each step is O(2d), so up to 8 steps is a few hundred FLOPs per head. Then o = Ô_{t0}ᵀ q̃ + Σ_j v_j(stuff), with the branch terms built in the same backward pass.
- **Commit every m = 8 writes:** dequantize, apply the 8 rank-1 transitions and the 8 writes, then quad-encode once.
- Stagger the commit phase by head (head h commits when t ≡ h mod 8) so the load per step stays flat. This is standard load levelling from operations.

**Bytes.** Exactly 6,997,856 B, the same as the incumbent. No width moves, so the closed quantity is untouched.

**Run-time cost.** Re-encodes drop 8×. Rank-1 work per 8 tokens is about the same as PW. The read adds about 2·d·8 FLOPs per head. Report measured tok/s next to the unchanged codec, as G-97 requires.

**Concrete case.** Take a G2 head (layers 10–14, the largest share, `finding_exp1.md:35`) at 2 bits with a ≥ 0.999.
- PW-S8 commits at every write: 8 independent residuals of Δ²/12 each per 8 tokens, and each lives for about 1,000 steps.
- The proposal commits once per 8 tokens: 1 residual per 8 tokens.
- The log entries are rounded once, at a scale of one write, which is far smaller than ‖S‖ (Remark 5.4).

**Predicted score.**
- KL level: dKL ≈ 0.018 (from the derivation above), against 0 for the incumbent.
- Accuracy: unknown. Run the KL test first. The ceiling is +8.3 pp.

**What retires it.**
- The kill condition of §3, or
- no accuracy gain over HX1017+quad on the 350 dev items at equal bytes.

**Control.** Use the same unpropagated FP8 log with p = 1 (commit every step; same bytes and same format). If that arm gets the gain, the cause is that the branches are no longer re-rounded, not the fewer state re-encodes.

**Nearest published method.** [GGA+PW, 2610.39931 §4.3](https://arxiv.org/html/2610.39931v1) decides the same queue and bytes, but re-quantizes the state every step and propagates branches. This idea re-quantizes once per m writes and replays the transitions at read.

**Overlap with `tried.md:51`.** This is close to B1, "R1 whole-queue fold (re-encode once per 8 writes)". B1 was not run; it was set aside on a forecast of 60% MATH against HX1017's 66.24%. What is different now:
1. E-0185 has since measured that the per-write re-encode residual carries about 97% of the window KL (F = 0.0205 of 0.0211).
2. The buffer precision now follows a derived rule (the FP8 log in the PW slot, zero added bytes) instead of a bf16 buffer.
3. A KL-level kill test runs before any accuracy job.

**Sources:**
- [Hallman & Ipsen, arXiv 2203.15928](https://ar5iv.labs.arxiv.org/html/2203.15928)
- [Blanchard, Higham, Mary, SIAM J. Sci. Comput. 2020](https://epubs.siam.org/doi/pdf/10.1137/19M1257780) (search result only)
- [GGA+PW, arXiv 2610.39931](https://arxiv.org/html/2610.39931v1)
