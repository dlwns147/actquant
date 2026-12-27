**Use decay in the price, and test it as part of the joint queue.** The contribution worth pursuing is a single price for recurrent-state and KV downgrades that accounts for how the deployed codec changes retention over the rest of generation. The records already show that decay can matter for width selection. They do not yet show that a decay-explicit price improves the corrected queue. **Arm Q at N4 `.60` need not wait for this derivation.**

### What the current price sees

`price103.py` propagates each write error through the later reads and delta-rule writes on the recorded text. This includes native gate decay and overwrite of the **error itself**. Its codec replay can also pick up **width-induced decay of the content** on those finite windows. `sched179.py` then turns those measurements into a fixed rate for each state width. It does not propagate the difference in retention between two widths from the actual switch token through the remaining writes. The scattered and coherent squares contain evidence about noise and reinforcement, but their maximum does not estimate the variance and temporal covariance of the propagated error under the final write constants. [price103.py](../../../experiments/E-0194/code/price103.py) · [sched179.py](../../../experiments/E-0194/code/sched179.py)

A2 is the strongest reason to test the distinction. Its objective was the sum of \(1-\exp(a_{h,w}m_h)\), with extra decay \(a_{h,w}\) and native memory length \(m_h\), subject to a squared-damage guard of 1.5 times the minimum. At equal bytes, A2u beat DB7v by **8.2 points natural and 5.5 with an enforced end** on 746 fresh items, one seed, with the same codec and kind of compensation. The squared prices nevertheless put A2 about 1.8 times above the corresponding square-optimized maps. Step 178 lets that price choose the final widths, so it can discard a placement that helped A2. The size of that risk under the corrected law is unknown. Step 177 failed to hold the law for its proposed map, and step 178 passed its mean-law checks for served cells. The correction targets mean width-induced decay **relative to A2F’s chosen law**, which itself can deliberately forget. Residual mean error, noise and covariance can still differ by width. [plan.md](../../../experiments/E-0194/plan.md:714) · [log.md](../../../experiments/E-0194/log.md:1940) · [wid171.txt](../../../experiments/E-0194/wid171.txt) · [verdict178.txt](../../../experiments/E-0194/verdict178.txt)

### One price in nats per byte freed now

At token \(n\), compare holding the current width with taking the downgrade now. Use the same fixed continuation traces, reference logits and remaining-length distribution for both paths. For a recurrent head, let \(x_t\) be its reference state, \(A_t\) the native transport through decay and overwrite, and \(a^w_t\) the measured **residual log retention change** at width \(w\) under its deployed constants, relative to the chosen law. Write \(A^w_t=e^{a^w_t}A_t\). With \(\eta^w_t\) the remaining write error after removing that retention component, the state deviation obeys

\[
d^w_t=A^w_t d^w_{t-1}+(A^w_t-A_t)x_{t-1}+\eta^w_t.
\]

Initialize \(d_n^w\) with the actual conversion error for the downgrade and the current deviation for the hold path. Expanding the recurrence transports each injection at \(s\) by \(A_t\cdots A_{s+1}\exp(\sum_{j=s+1}^{t}a^w_j)\). This both propagates errors and accumulates the effect of changing retention on content already held. If the stored law coefficient is a fractional change per write, use \(\log(1+a)\) as the exponent. Estimate the residual and its dependence across writes from the same replay. Adding a separate decay penalty to the existing unseparated residual would count some of the mean error twice.

Project \(d_t^w\) to a logit displacement \(z_t^w\) through the recorded model reads. Conditional on a reference trace, let \(\mu_t^w\) and \(\Sigma_t^w\) be its mean and covariance and \(F_t=\operatorname{diag}(p_t)-p_tp_t^\top\) the reference categorical Fisher. The second-order expansion of next-token KL gives the queue price

\[
\boxed{\displaystyle
\frac{
\mathbb E_{\text{traces}}\sum_{t>n}
\Pr(L\ge t\mid L>n,\text{request})\,
\Delta_{\text{hold}\,\to\,\text{cut}}
\left[\tfrac12\big((\mu_t^w)^\top F_t\mu_t^w+
\operatorname{tr}(F_t\Sigma_t^w)\big)\right]
}{
B_{\rm hold}(n)-B_{\rm cut}(n)
}}
\]

Use the decode limit and the frozen survival curve for the sum, and packed bytes actually released at \(n\) for the denominator. For KV the same recurrence has identity storage transport and \(a=0\). Inject conversion error into the completed blocks once and quantization error into each future entry at insertion. Each stored error persists and is weighted by its actual later attention reads. There is no fitted state–KV exchange rate or retention cutoff. This is a local fixed-trace KL approximation. In particular, step 141 already rejected extrapolating the whole damage curve from one scalar lifetime per head. [plan.md](../../../experiments/E-0194/plan.md:1177)

With a single injection and fixed gates, the state term has STEPQuant’s readout Gramian form. With stationary independent write noise and a long horizon, it has the steady-state Gramian form of *Low-Bit Recurrent States*. Using native retention alone as a proxy for sensitivity recovers DAMP’s allocation rationale. What remains beyond those three is pricing **a live width transition under a chosen corrected write law**, with residual retention drift and noise over the remaining decode, against KV transitions in the same hard-cap queue. [STEPQuant](https://arxiv.org/html/2609.38169v2) · [Low-Bit Recurrent States](https://arxiv.org/html/2609.30950v1) · [DAMP](https://arxiv.org/html/2608.27513)

### The cheapest decision test

Freeze the formula, calibration split, survival curve, constants and endpoints before computing the new scores. Score **A2, DB7, I7, G8 and HX1017** on the archived traces, alongside A2’s retention objective and the current squared price. Freeze these directional predictions:

- **A2u ahead of DB7v** at equal bytes, with enforced-end accuracy primary and natural accuracy beside it.
- **HX1017 ahead of I7** under the same KV rule and assembled constants. Step 114 gives a 7.3-point enforced-end gap even though I7 has about 40% of HX1017’s fixed-text KL.
- **G8 ahead of I7** on the recorded same-KV enforced-end comparison. Treat G8 versus HX1017 as unresolved. G8 uses 8.54 MB versus 7 MB, and the main joint comparison changes the KV schedule. The five maps do not support a single strict accuracy ranking. [log.md](../../../experiments/E-0194/log.md:2182) · [log.md](../../../experiments/E-0194/log.md:2222)

Then replay the N4 `.60` byte walk with the same legal menu and KV setting. Freeze the existing benchmark of **Q 0.83 versus R 1.03 nats/text through the common 4,040-token range**, with both forecast to hold 5,120 tokens. Report which exchanges and final widths change, how many bytes change hands, and whether the new ranking improves held-out damage. A head with residual excess forgetting should become more expensive when many writes remain. The effect can be small where correction holds, so the forecast is a conditional change in ordering, not a guaranteed gain for Q. Use the constants of each recorded accuracy arm for retrodiction and the final served constants for the queue. Keep KV codec, width schedule and exact window fixed within comparisons. The aggregate price files cannot recover the required decay–residual cross moments. The raw replay inputs referenced under `/SSD/actquant_rloop` were unavailable in this workspace, so I verified the recorded comparisons without calculating a new ranking. [forecast179_served.txt](../../../experiments/E-0194/forecast179_served.txt)

**Proceed with the existing Q gate.** The served-menu forecast clears the 10% improvement threshold at N4 `.60`. Q still needs the fresh-text transition and measured-damage checks already specified. The decay price earns a place in the method if it reverses the documented ranking failures and improves decisions under the final constants. The joint queue is the contribution to test now. [plan.md](../../../experiments/E-0194/plan.md:1557)