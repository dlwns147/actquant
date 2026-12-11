**I predict EVR(16K) concordance of 0.62 at 5.155 and 0.53 at 5.762.** I would reject prediction (a) as a joint forecast. The panel gives some reason to expect a Q/K-sensitive metric to beat J at 5.155. At 5.762 the same signal is weaker. These are forecasts for the proposed EVR, not measured EVR scores.

### 1. Three mathematical checks

**JSD.** With natural logs and a small logit perturbation \(\delta z\), the coefficient \(1/8\) in \(\mathrm{JSD}=\tfrac18\operatorname{Var}_p(\delta z)+O(\|\delta z\|^3)\) is correct. Write \(e=1-p_1\), and let \(\mu_r,V_r\) be the conditional mean and variance of the perturbation among the remaining classes. Then
\[
\operatorname{Var}_p(\delta z)
=e(1-e)(\delta z_1-\mu_r)^2+eV_r.
\]
Confidence therefore suppresses local JSD for bounded perturbations. The runner-up gap \(m\) alone does not determine that suppression. The exact odds are \(e/(1-e)=\sum_{j>1}\exp(z_j-z_1)\). With \(k\) tied runners-up at gap \(m\), the odds are \(k e^{-m}\). The claim that prose dominates measured J requires token-level evidence about both confidence and perturbations. The Taylor expansion also cannot price errors large enough to cross a large margin.

**Flip probability.** Even with iid \(N(0,\sigma^2)\) score errors, the proposed product is wrong. Every comparison contains the same winner error. Conditioning on its standardized value \(u\) gives the exact survival probability
\[
P(\mathrm{keep}\mid g)=\int \phi(u)\prod_{i\ne *}\Phi(u+g_i/\sigma)\,du .
\]
A three-key test settles the distinction. As two positive challenger gaps approach zero, exchangeability gives survival \(1/3\). The proposed product gives \(1/4\), overstating flip risk as \(3/4\) versus \(2/3\). Its individual two-key probabilities are correct.

**Length law.** For a randomly selected challenger's nonnegative gap with smooth density \(f_n\) at zero, the leading *expected number of overtakes* is
\[
(n-1)f_n(0)\int_0^\infty\Phi[-g/(\sqrt2\sigma)]\,dg
=(n-1)f_n(0)\,\sigma/\sqrt{\pi}.
\]
The draft's coefficient is too large by \(\sqrt2\). Turning the count into a flip probability also requires simultaneous overtakes to be negligible. If \(f_n\) is instead the **runner-up** gap density, it already describes the nearest of all challengers, so multiplying by \(n-1\) counts the competition twice. Neither interpretation establishes the claimed 4× or 256× multiplier. The winner, the gap density and the accessible keys can all change with length. Measuring gaps at the target length remains justified independently of that law. [Derivation under review](/login2-data/leesangjun/SJ/actquant/twin/codex/R10_claude.md)

### 2. What breaks in the four-table variance model

| Component | Implementation consequence |
|---|---|
| Rotation and K quantization | When rotation is enabled for K, the fake path computes \(Q_g(KH)H^\top\). The score error therefore projects rotated-coordinate rounding errors against \(qH\). The wrapper supports a random orthogonal basis and per-layer plain overrides. `fake_quant` computes each channel's min/max over a contiguous group of tokens and rounds deterministically. The range formula is right, but \(\Delta^2/12\) is a high-resolution approximation. Tokens share a grid, and group extrema land at its endpoints up to numerical precision. [Rotation](/login2-data/leesangjun/SJ/actquant/search/model/kv_rotation.py:97) · [Quantizer](/login2-data/leesangjun/SJ/actquant/search/quant/kivi_utils/new_pack.py:280) |
| Residual and sink | The no-cache path rounds the quantizable K prefix down to a complete group, keeps the tail at full precision for quantization, then applies ThinK to the whole sequence. It has no sink exclusion there. Fake-cache prefill uses complete residual blocks for K and can commit all K at an exact block boundary. It rounds the protected K sink prefix **up** to a K group. That prefix can still be ThinK-masked. Thus a sink winner and an old challenger can have very different error distributions, even within one head. [No-cache path](/login2-data/leesangjun/SJ/actquant/search/model/kivi_utils.py:43) · [Cache sink and prefill](/login2-data/leesangjun/SJ/actquant/search/model/KIVICache.py:973) |
| ThinK | The mask ranks channels by mean squared K times mean squared recent Q, normally using the last 32 queries and averaging query heads that share a KV head. On the Qwen fake-cache path the mask is computed from old prefill keys, passed into the cache, and applied before and after quantization of committed keys. The no-cache path computes it after quantization. Changing Q/K weights can change which channels survive. Masking also changes the ranges seen by rotated quantization. A pruning count alone cannot specify a signed score error or its covariance with rounding. [Mask rule](/login2-data/leesangjun/SJ/actquant/search/model/KIVICache.py:25) · [Qwen cache setup](/login2-data/leesangjun/SJ/actquant/search/model/qwen3_kivi.py:68) |
| AWQ and Q/K projections | The shared AWQ scale is selected by **\((b_q,b_k,b_v)\)**. Changing V projection bits can therefore change Q/K error at fixed Q/K bits. Qwen also applies headwise Q/K RMS normalization before RoPE. Even on fixed teacher activations, the first-order query perturbation is \(R_t\,D\mathrm{Norm}_{W_qx}[\delta W_qx]\). A radial projection error can largely disappear under normalization. Separate raw-projection bit tables miss both effects. [AWQ tuple lookup](/login2-data/leesangjun/SJ/actquant/search/quant/awq_table.py:298) · [Qwen projection order](/login2-data/leesangjun/SJ/actquant/search/model/qwen3_kivi.py:58) |

The relevant random variable for challenger \(i\) is the **score-error difference** \(e_i-e_*\). The same \(\delta q\) contributes \(\delta q^\top(k_i-k_*)/\sqrt d\), which can be small even when both marginal score errors are large. Adding four marginal variances loses that cancellation, signed pruning bias, cross-source covariance, and the \(\delta q^\top\delta k\) interaction. Teacher activations also omit upstream changes to later-layer inputs. The proposed sum can serve as a heuristic, but the implementation does not justify interpreting it as a calibrated flip probability.

### 3. Can search exploit it?

Yes. A direct counterexample to \(a_*\) weighting is a head whose two leading keys have identical values. Swapping their attention masses changes the head output by exactly zero at any \(a_*\). More generally, swapping masses \(a_*,a_i\) changes the output by \((a_*-a_i)(v_i-v_*)\), before the output projection. Near a tie, a tiny perturbation can flip rank while moving almost no mass. Conversely, many small mass shifts can change the output with the winner intact.

At fixed memory, search can improve EVR by moving bits from V cache, \(W_o\), or the MLP into scored Q/K choices. Retrieval can then identify the same key more reliably while delivering a worse value or producing a worse answer downstream. The AWQ tuple gives \(W_v\) an indirect effect on scores, but EVR still omits the direct value error. This is an exploitable allocation incentive even on retrieval tasks.

### 4. One change that stays derived and cheap

**Replace the four variance tables with a layer-local empirical flip table.** Capture teacher layer inputs, positions and sampled queries once. Offline, replay each distinct local QKV bit tuple and K-cache setting on those inputs through the actual normalization, RoPE, mask and fake-cache operations. For each sampled query, compare the perturbed winner over its accessible keys with the teacher winner. Store the mean teacher-\(a_*\)-weighted flip indicator per layer and setting.

This changes the estimator while preserving EVR's stated target. It handles the shared winner, signed errors and local interactions directly. Candidate scoring remains one lookup per layer plus a sum, with no model forward per candidate. The cost moves into table construction and grows with the number of distinct local tuples. Neither the one-hour build estimate nor the claimed speedup has been verified. Frozen upstream activations and the output blind spots remain limitations.

### 5. What the panel actually supports

I recomputed the target from the underlying 16K item scores using the panel script's shared-item deltas against `s0le`. I interpreted “Recall + RAG + Re-rank” as an equal-weight mean of the three families, with the four RAG tasks averaged within RAG. I compared every within-budget pair and gave predictor ties half credit. As a check on the forecast, I also scored three simple architecture-only predictors with equal layer weights. The two bit predictors favor smaller mean \((2^b-1)^{-2}\). [Panel rows](/login2-data/leesangjun/SJ/actquant/search/save/rule/panel_rows.json) · [Panel evaluation](/login2-data/leesangjun/SJ/actquant/search/tests/analysis/panel_trust.py) · [Reference output](/login2-data/leesangjun/out/actquant/cpu/ptrust_1686457.out)

| Predictor | 5.155 | 5.762 |
|---|---:|---:|
| J, measured on pairs with both J values | 18/55 = 0.327 | 25/45 = 0.556 |
| Q/K projection bits alone | 0.735 | 0.573 |
| K-cache bits alone | 0.591 | 0.436 |
| Fewer pruned K channels | 0.538 | 0.391 |
| **Proposed EVR, my forecast** | **0.62** | **0.53** |

The architecture checks use all 66 and 55 pairs respectively. J is missing for `rashR1` at 5.155 and `jctlsel` at 5.762, so an eventual “beats J” claim must compare EVR and J on the same 55 and 45 pairs. The 5.155 projection-bit result leaves a credible route above 0.65. At 5.762 every arm ties on Recall, and both cache-only predictors order the combined target below chance. That budget is the stronger reason to doubt the joint threshold. Failure there would test this estimator and its weighting on this panel. It would leave the broader hypothesis that attention retrieval matters unresolved.