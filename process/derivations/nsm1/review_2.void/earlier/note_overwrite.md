## 1. Quantity and codec transition

Deterministic GGA+PW can preserve the effect of an earlier same-key write past a full overwrite and queue turnover. The 3-bit construction below gives a nonzero later read. E-0139’s 130–270× price gap can also occur without any overwrite, so the gap leaves the mechanism on the recorded traces unidentified.

Use a \(K\times V\) state and column vectors \(k,q,v\). In real arithmetic the unquantized update and read are
\[
A_t=a_t(I-\beta_t k_tk_t^\top),\qquad
W_t=\beta_t k_tv_t^\top,\qquad
F_t(X)=A_tX+W_t,\qquad
o_t=F_t(X)^\top\hat q_t,
\]
where \(a_t=\exp(g_t)\) and \(\hat q_t\) includes the \(K^{-1/2}\) scale. E-0139 fixes the input trace, width, GGA weights, queue length and starting reference for each comparison. Its price is the equal-trace mean of \(T^{-1}\sum_t\|D_t^\top\hat q_t\|^2\). Replay uses the **post-store** state difference \(D_t=X_t-S_t\). One-step propagates its own difference with the same \(A_t\) and injects \(G_b(S_t)-S_t\) every token, without PW. [E-0139 p1](e139_p1.md)

The checked-in p74 `_fdec` stores the logical matrix \(X\) and eight queue entries, oldest first. Each entry holds E4M3 codes and separate fp32 scales for decoded vectors \(p_j,u_j\). The conceptual GGA part is \(O=X-\sum_j p_ju_j^\top\). At prompt end the kernel stores \(G_b(S_{\rm prompt})\) and clears the queue. For each subsequent token in the ordinary low-bit path:

1. Compute \(Z=F_t(X)\) in the kernel’s order: decay, key dot product, delta, rank-one add. Set \(d_j=A_tp_j\) and \(r_j=\mathcal Q_8(d_j)\). For a vector \(z\), \(\mathcal Q_8\) uses \(s=\max|z|/448\), clips \(z/s\) to \([-448,448]\), casts to E4M3 and decodes with \(s\). Zero vectors use zero scale.
2. Emit the read
   \[
   \operatorname{bf16}\!\left(
      \operatorname{fp32}(\operatorname{bf16}(Z^\top\hat q_t))
      +\sum_{j=0}^{7}u_j(r_j-d_j)^\top\hat q_t
   \right).
   \]
   This includes the correction from re-rounding old PW entries. The current GGA fit and the FP8 conversion of the new write first affect later reads.
3. Starting from \(Z\), subtract \(d_ju_j^\top\) in queue order, subtract \(W_t\), and add the re-rounded oldest entry \(r_0u_0^\top\). Call the result \(M_t\). Store
   \[
   X_t=G_b(M_t)+\sum_{j=1}^{7}r_ju_j^\top
          +\mathcal Q_8(\beta_t k_t)\mathcal Q_8(v_t)^\top
   \]
   by adding the surviving entries in order and the new one last. Shift the surviving codes and scales down one slot, retaining their value codes and scales. Append the new pair.

Here \(G_b\) is an adaptive fit. It takes the square root of mean absolute magnitude divided by the row weight, using groups of 32 columns at 2 bits and the whole row at 3 bits. It clamps and casts the row factors to fp16, sets provisional column factors from the maximum normalized magnitude divided by \(q_{\max}=3\), and chooses provisional codes. It refits each column factor by weighted least squares with squared row weights, clamps and casts it to fp16, then recodes and reconstructs. These steps and their displayed operation order specify the source transition. The algebraic simplifications below use real arithmetic. The local p74 source was available, but the `/SSD` copy imported by the harness and the deployed bf16 input path were not independently verified. [p74 fused decode](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0128/code/p74/fq125.py:175) · [E-0139 harness](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0139/code/cap139.py:15)

## 2. What an overwrite erases

For a fixed unit key \(k\), write \(Y_t=k^\top\Delta X_t\) for the difference between two states given identical subsequent inputs. Unquantized, \(Y_t=a_t(1-\beta_t)Y_{t-1}\), while the perpendicular difference contracts by \(a_t\). After eight identical steps, the unquantized key component is multiplied by \([a(1-\beta)]^8\). A single \(\beta=1\) step erases it exactly.

For the codec, define \(\xi_t=X_t-F_t(X_{t-1})\), including any arithmetic residual. The paired identity is exact:
\[
Y_t=a_t(1-\beta_t)Y_{t-1}+k^\top(\xi_t^+-\xi_t^-).
\]
An injection common to both branches cancels. A residual difference created by their different old queue or matrix contents is a causal effect of the earlier write, even if the codec converts an old perpendicular error into a new key-direction error. After eight common updates, all entries present at coupling have been evicted. The remaining queue entries match because each was appended from common inputs and its key factor was advanced by common gates and keys. Any remaining logical difference resides in the stored matrix.

The rounding conditions apply to **codes and decoded scales**. For an interior positive or negative E4M3 code \(c\), the normalized input must lie between the midpoints to its two neighboring codes, with the codec’s tie rule at the endpoints. For 3-bit GGA, the normalized entry must lie in the clipped nearest-even cell of its integer code. The 2-bit cells are split at \(-2,0,2\). A GGA coalescence check must also account for the provisional fit and the final fp16 row and column factors. If the two runs have matching queue entries and both yield the same decoded GGA tile on a step, their stored states coalesce exactly and all future reads agree. In the real-arithmetic special case where the matrix perturbation and every differing queued contribution are purely parallel to \(k\), a full overwrite annihilates those differences before rounding. Oblique FP8 factors can violate that condition.

**A reachable 3-bit example.** Use the direct normalized-key kernel inputs, uniform GGA weights, zero initial state and empty queue. Pad \(k=(6,5,1,1,1)/8\) with zeros and let \(v\) be one output basis vector. At token 0 use \(a=\beta=1\) and write \(v\) in one branch and zero in the other. The unquantized difference is \(kv^\top\). In the codec the nonzero branch appends a key factor \(P\) with E4M3 codes \((448,384,72,72,72)\) at scale \((3/4)/448\).

- At token 1 give both branches \(a=\beta=1\), the same key and zero value. The unquantized pair coalesces. The codec transports \(P\) to \((I-kk^\top)P=(-102,171,-81,-81,-81)/14336\) in real arithmetic. The normalized magnitudes of the nonmaximal entries are about \(267.2\) and \(212.2\), inside the cells \((248,272)\) and \((200,216)\). The decoded factor is therefore \(R=s(-256,448,-208,-208,-208)\), where \(s=171/(14336\cdot448)\). Its key projection is \(k^\top R=10s\).
- At tokens 2–8 use the same key, \(a=1,\beta=0\) and zero values. This FP8 factor re-encodes to itself and at token 8 enters GGA on eviction. In the active column, the provisional 3-bit codes are \((-2,3,-2,-2,-2)\). After refitting, the normalized magnitudes are approximately \(2.21,2.93,1.99,1.99,1.99\), inside the same final code cells. With uniform weights the decoded column is proportional to \((-2\sqrt{256},3\sqrt{448},-2\sqrt{208},-2\sqrt{208},-2\sqrt{208})\), whose key projection is positive. The fp16 scale casts leave both the cell assignments and the sign intact.
- At token 9, with the same nonwriting update and \(\hat q=k/\sqrt K\), the emitted read sees the nonzero key projection before another GGA writeback. Its bf16 cast remains nonzero. The queue has identical contents across the two branches.

The fractions describe the real-arithmetic calculation, and the decimal values locate the codes relative to their rounding boundaries. This is an existence result for the source transition with uniform weights and specified kernel inputs. It does not establish incidence at the recorded head weights or gates.

## 3. Identifiability and signal against noise

At each token the paired residual difference is unknown, including both its direction and its projection after later transport. Each reported price contributes one scalar per head and width after aggregation. Even the two exact prices would give only two squared sums containing the energy of individual injections and their signed cross-time terms. The 64-token low-movement proxy adds no observation of the coupled earlier-write difference.

The strongest existing association is the proxy–price-ratio Spearman of \(-0.77/-0.82\). The 6–11 band has the highest 2-bit proxy median, 6.8%, and the largest changes in top-set membership, 28.2%/33.3%. Both branches of the mechanism question can produce those patterns. There is no reported paired standard error for the price ratio, membership changes or a post-overwrite read difference, so a two-SE detectable effect or required length cannot be computed from these facts. The global rank intervals both include 0.95. For a downstream paired price comparison, the two-SE threshold is \(2\sqrt{\mathrm{SE}_A^2+\mathrm{SE}_B^2-2\,\mathrm{Cov}(\hat A,\hat B)}\). The individual SEs alone would leave that threshold unidentified. [E-0139 reading](reading.md)

## 4. Length scaling and implications for the prices

An exact no-overwrite counterexample uses a constant scalar reference \(x\), \(A=1\), a fixed idempotent grid \(Q\), and a constant read projection. Replay starts from \(Q(x)\) and keeps \(e=Q(x)-x\) on every step. One-step starts at zero and injects the same signed \(e\) every step, reaching \(te\). The replay/one-step price ratio is
\[
\frac{Te^2}{e^2\sum_{t=1}^Tt^2}=\frac{6}{(T+1)(2T+1)}.
\]
Trace normalization cancels from the ratio. This gives an arbitrarily large gap through coherent reference injection alone. At short horizons, a slowly decaying coherent error can produce cubic summed cost, while repeated independent injections produce quadratic summed cost. At long horizons with a finite decay time, both can become linear in length with different coefficients.

Under lht1’s time-uncorrelated, stationary model with geometric energy kernel \(K(\ell)=\kappa r^{\ell-1}\), the injection component of cost is exactly \(\frac12\sum_{\ell=1}^{T-1}(T-\ell)K(\ell)\). With \(\tau=(1-r)^{-1}\), this is approximately \(\kappa T(T-1)/4\) for \(T\ll\tau\) and \(\kappa T\tau/2\) to leading order for \(T\gg\tau\). E-0139’s one-step recurrence propagates signed deterministic residuals, so its price already includes coherent cross terms. The observed ratio rules out numerical interchangeability of the two local prices on these traces. It cannot estimate \(\tau\), quantify the cross terms, or test the independent-injection law by itself. A short window leaves the tail and the allocation ranking at longer lengths unidentified. Finer GGA cells alone also leave the FP8 PW path in place. When both quantizers become identities in real arithmetic, the unquantized overwrite law is recovered. [lht1 review](lht1_review_1.md)

For **E-0138**, the 2K adjoint price A, the lifetime-adjusted B, and the 16K adjoint price C all retain the injection model used to form their price. Extending C’s backward horizon changes the sensitivity to earlier writes and does not establish that its injected residuals match carried GGA+PW. The E-0139 ratios supply no calibration factor for A–C or for the cap-probability arm D. For **E-0140**, PW-retaining replay \(R\) supplies the fixed-input codec trajectory. The layer sensitivity multiplying \(R\), the Gramian approximations and the resulting plan choices still require the planned paired whole-plan JSD comparison. A common positive multiplier on all prices preserves an additive fixed-budget optimizer. The relevant prediction is a feasible exchange’s cost difference, such as \(P_h(2)-P_h(3)\), and the two width-wise rank correlations do not determine that difference. [E-0138 brief](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0138/calls/exec_p1.PROMPT.md) · [E-0140 brief](/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0140/calls/exec_p1.PROMPT.md)

```analysis_note
settled: ["For a unit repeated key, the unquantized key-direction multiplier is exactly a(1−β) in real arithmetic. A reachable 3-bit GGA+PW pair with uniform weights retains a readable effect after β=1 and all eight old queue entries turn over.", "Coherent reference rounding yields an arbitrarily large replay/one-step gap even without an overwrite. The observed 130–270× gap cannot distinguish that cause from survival or calibrate downstream prices."]
unknown: "The paired emitted-read difference attributable to an earlier same-key write after full queue turnover at a decision-relevant overwrite under the recorded codec settings."
cheapest_check: "Use one recorded prefix relevant to a disputed exchange. Couple reachable states by varying only the earlier write, carry both through the same overwrite and eight common updates, and compare the first subsequent emitted read with the unquantized paired read. A resolved codec difference when the unquantized difference is erased supports survival on that prefix. Equality retires that instance."
not_worth_measuring: ["More aggregate replay/one-step ratios or 64-token stuck-cell counts to identify overwrite survival. Neither conditions on the fate of an earlier write.", "Width-wise absolute-price ranks as a test of allocation. The decision depends on marginal equal-byte exchanges and paired downstream cost."]
needs_derivation: "A general erasure or persistence guarantee for the deployed gate range, adaptive GGA weights and reachable PW queue contents would require a full derivation and proof review."
```