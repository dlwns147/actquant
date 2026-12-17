Keep the 2K Eq. 8 allocation. The stored replay and one-step prices cannot identify the same-adjoint re-injection price, and SRP-1’s named 4↔6-bit prediction gives the sixth bit to h29, the same choice as 2K Eq. 8. The 4K reversal is evidence that the adjoint horizon can change a close decision. It does not establish a reversal from changing the price at 2K.

## 1. What the reported ratio measures

Fix a trace, head, width, reference inputs, and readout \(B_t\). Write the exact fixed-input error recurrence as \(E_t=A_t E_{t-1}+\xi_t\), where \(A_t\) includes decay and erasure and \(\xi_t\) is the new storage error on the actual codec trajectory, including PW. The one-step proxy propagates \(\eta_t=Q_b(S_t)-S_t\), the snapshot error on the reference trajectory, through the same recurrence. Let \(\Phi_{ts}=A_t\cdots A_{s+1}\) and \(z_{ts}(u)=B_t\Phi_{ts}u_s\). Write \(z_{t0}\) for the propagated initial error. For either injection sequence \(u\), the read price is exactly

\[
\begin{aligned}
P(u)&=J_u+C_u+I_u,\\
J_u&=\left\langle\sum_{s=1}^{t}\|z_{ts}(u)\|^2\right\rangle_t,\\
C_u&=2\left\langle\sum_{1\le s<r\le t}
          \langle z_{ts}(u),z_{tr}(u)\rangle\right\rangle_t,\\
I_u&=\left\langle\|z_{t0}\|^2+
         2\sum_{s=1}^{t}\langle z_{t0},z_{ts}(u)\rangle\right\rangle_t .
\end{aligned}
\]

Here the outer average follows p1’s per-trace token normalization and trace averaging. \(C_u\) and the mixed part of \(I_u\) are signed. \(I_u=0\) for a zero-initialized proxy. The expansion uses every write, even when only some read positions are scored.

Let \(M=\langle\|B_t\eta_t\|^2\rangle_t\), the instantaneous snapshot moment in the read metric. Where the denominators are positive,

\[
\frac{P(\xi)}{P(\eta)}
=\frac{\underbrace{P(\xi)/M}_{\text{actual state versus snapshot moment}}}
       {\underbrace{J_\eta/M}_{\text{diagonal propagation}}\,
        \underbrace{[1+(C_\eta+I_\eta)/J_\eta]}_{\text{signed temporal and prefill correction}}}.
\]

The numerator itself contains \(J_\xi+C_\xi+I_\xi\). A small numerator could therefore come from smaller actual injections, cancellation, a different initial-state contribution, or a combination. In the constant scalar, stationary, fixed-readout approximation, \(J_\eta/M=1/(1-a^2)\). The familiar \(1-a^2\) ratio also requires \(P(\xi)=M\) and a zero net denominator correction. The p3 gate is a W16 average from different tokens and arithmetic. Using an alternate corpus gate left the discrepancy largely intact, but neither gate measures the actual W4 directional propagation in \(J_\eta\). [E-0139 p1](e139_p1.md) · [E-0139 p3](e139_p3.md)

## 2. What the stored aggregates identify

There are two independent read totals per head and width. Within each total, the diagonal, temporal cross term, and prefill contribution enter through one sum. Even after fixing the scalar lifetime and assuming zero proxy prefill, the normalized ratio \(z=[P(\xi)/P(\eta)]/(1-a^2)\) gives one equation, \(z=\nu/\kappa\), for two unknowns, \(\nu=P(\xi)/M\) and \(\kappa=P(\eta)/J_\eta\). For any observed positive pair of totals, a numerator-only model can take \(J_\eta=P(\eta)\), \(M=(1-a^2)P(\eta)\), and \(\nu=z\). A denominator-only model can take \(M=P(\xi)\), \(J_\eta=M/(1-a^2)\), and \(\kappa=1/z\), provided that inflation is feasible. It is feasible for all four named p3 cells, as shown below. The layer-output Gram in p2 preserves inner products across heads and widths at matched output positions. It cannot recover inner products across injection times or the same-adjoint snapshot moment.

The allocation price is a different quantity. On the fixed p4 E cuts with their 2K adjoints, put \(W_t=\operatorname{diag}(g_{tk}^2)/(2N)\), and sum over those cuts. Eq. 8 uses \(A_{hb}=\sum_t\|\eta_t\|_{W_t}^2\), while SRP-1 uses \(R_{hb}=\sum_t\|\xi_t\|_{W_t}^2\). The exact recurrence gives

\[
R_{hb}=V_{hb}-U_{hb}-2C_{hb}^{W},\qquad
(V,U,C^W)=\sum_t
\left(\|E_t\|_{W_t}^2,\ \|A_tE_{t-1}\|_{W_t}^2,\
\langle A_tE_{t-1},\xi_t\rangle_{W_t}\right).
\]

The minimum aggregate for the width decision is the signed contrast of the four \(R_{hb}\) values, one for each of \((h1,4),(h1,6),(h29,4),(h29,6)\). Retain the four prices to recover the normalized margin. To check A6 as well, retain \(V,U,C^W\) per cell and use the stored matched \(A\), or accumulate it on the identical cuts and weights if only its margin is available. These sums test snapshot matching \(V=A\), the scalar weighted propagation relation \(U=a^2V\), and innovation orthogonality \(C^W=0\). In the scalar model \(U=a^2\sum_t\|E_{t-1}\|_{W_t}^2\). Finite-window stationarity cannot be inferred by shifting the sum because \(W_t\) varies. Carry the actual prefill state into replay, and score its initial injection separately only if the price includes that write.

For any price \(X\), define \(G_h^X=X_{h,4}-X_{h,6}\) and \(\Delta_X=G_{29}^X-G_1^X\). The named swap reverses 2K Eq. 8 exactly when \(\Delta_R<0\). Equivalently, with \(\delta_h=G_h^R-G_h^A\),

\[
\delta_1-\delta_{29} > 0.124\bigl(|G_1^A|+|G_{29}^A|\bigr).
\]

If both Eq. 8 gains are positive and \(G_h^R=k_hG_h^A\) with \(k_h>0\), reversal requires \(k_1/k_{29}>1/0.7794\simeq1.283\). A zero contrast is a tie. A contrast whose uncertainty spans zero does not establish a width change. [SRP-1 derivation](srp1_derivation.md) · [E-0139 p2](e139_p2.md)

## 3. Signal and noise

The supplied facts give no paired SE for the four 4/6-bit prices, their contrast, or p3’s read ratios. The two p4 trace halves reproduce the named horizon reversal, but their absolute margins are unavailable and one split is insufficient to estimate an SE. For the price comparison, the relevant noise is the SE of the **paired swap contrast**. In general,
\(\operatorname{var}(X-Y)=\operatorname{var}(X)+\operatorname{var}(Y)-2\operatorname{cov}(X,Y)\).
Separate price SEs, head ranks, and counts of overlapping swaps cannot supply it.

E-0140 shows the practical difference. Queue-preserving A–B has a gap of \(1.4\times10^{-3}\) against \(2\,\mathrm{SE}=9.2\times10^{-4}\). The arm–C gaps of \(1.4\)–\(3.6\times10^{-3}\) are below \(2\,\mathrm{SE}=1.72\times10^{-2}\). At fixed effects and under independent-trace \(n^{-1/2}\) scaling, the latter gaps would require roughly 23–151 times the effective information for two-SE resolution. That is an algebraic extrapolation, especially fragile here because C is outlier-sensitive. For p2’s X2, \(|t|\simeq1.3\) across traces implies about \(2.4\times\) the effective information under the same approximation. Its narrow token-block interval cannot establish trace-level resolution. None of these SEs transfers to the named 4↔6 price contrast. [E-0140 p1](e140_p1.md) · [E-0139 p2](e139_p2.md) · [E-0138 p4](e138_p4.md)

## 4. Horizon and precision limits

Under A5’s geometric-energy approximation, a cut \(c\) with \(L_c\) available future tokens contributes \(w_{hc}S_{\min(H,L_c)}(a_h)\), where \(S_n(a)=(1-a^{2n})/(1-a^2)\). The ratio of the summed 4K and 2K gains is a **2K-gain-weighted** average of the cut ratios. A complete pair has ratio \(1+a^{4096}\). A cut ending by 2K has ratio 1. A cut ending between 2K and 4K has an intermediate ratio. The 44 identical windows contribute zero to the horizon difference, but can contribute substantial weight to the denominator. P4 reports 77 F4 windows reaching the trace end, and review 3 identifies 116 cuts for the full-window test. Use the actual cut-length mask for that subset or the clipped sum above for all 237 cuts. The pooled margins alone cannot identify either head’s decay. The 16K C comparison changes the cuts and cannot calibrate a horizon-only model.

For \(n(1-a)\ll1\), \(S_n\simeq n\). For \(n\) well beyond the decay scale it saturates. The corresponding fully coherent scalar accumulation grows as \(n^2\) at short times and saturates at \(1/(1-a)^2\) in energy. At \(a=0\), the scalar recurrence has no temporal accumulation. As \(a\) approaches 1, the separation between independent and coherent accumulation grows, and initial-state errors persist longer. At high precision, a uniform independent rounding approximation gives energy proportional to the squared rounding step. At low width the actual PW writes are state-dependent, and changing cadence changes the trajectory generating \(\xi_t\). Short windows or queue resets can therefore hide effects that accumulate even when the observed short-window ranks agree. E-0140’s reversal of the A/B/C ordering between queue-preserving and queue-reset scoring is an existing example. [E-0138 p4](e138_p4.md) · [SRP-1 review 3](srp1_review_3.md) · [E-0140 p1](e140_p1.md)

## 5. Competing causes and fits

- **Smaller actual replay moment.** With the scalar diagonal propagation and \(\kappa=1\), the L21 h1/h29 fits for \(\nu\) are \(0.0014/0.055\) at 2 bits and \(0.0039/0.039\) at 3 bits. This explanation predicts a small \(P(\xi)/M\) even after removing the denominator’s signed terms.
- **Coherent snapshot accumulation.** Setting \(\nu=1\) instead gives \(\kappa\) approximately \(690/18\) at 2 bits and \(256/26\) at 3 bits, using the displayed prices and gates. For a stationary scalar model with fixed readout, the maximal coherent multiplier over the independent diagonal is \((1+a)/(1-a)\), approximately 8,100 for h1 and 730 for h29. A mixture of independent and perfectly coherent snapshot components can attain each fit. The fitted coherent fractions of instantaneous snapshot variance are roughly 9%/2% at 2 bits and 3%/3% at 3 bits. These are feasibility parameters, with no reported sampling SE and no claim that the codec actually has this covariance. This explanation predicts \(P(\xi)/M\) near one and a large positive \(C_\eta+I_\eta\). Separating \(C_\eta\) and \(I_\eta\) then distinguishes ongoing coherence from the initial-state contribution.
- **Held-out width check.** Carry either model’s 2-bit corrections unchanged to 3 bits. Both predict h1’s ratio near \(7.2\times10^{-7}\) and h29’s near \(3.0\times10^{-4}\). The held-out values are \(1.9\times10^{-6}\) and \(2.1\times10^{-4}\), respectively. Across heads this invariance predicts a 3-bit/2-bit ratio of 1, versus a median of 2.1, with 89% above 1. Both width-invariant versions fail as quantitative read models. Allowing width dependence fits the observed cells but leaves the two causes confounded and supplies no calibrated 4/6-bit extrapolation. The loss of most of the stuck-cell correlation after conditioning on decay rank also leaves little support for using stuck rate as the missing predictor.
- **Geometric lifetime correction to Eq. 8.** Fit the two pooled p4 margins as though the cuts were complete and the gains geometric. They imply gain ratios \(r_{2K}=0.7794\), \(r_{4K}=1.1299\), and \(r_{4K}/r_{2K}\simeq1.45\). Under the shared A5–A6 decay assumption, the review’s tighter long-horizon bound gives \(G_1^R/G_{29}^R\lesssim0.18\), or \(m_R\gtrsim+0.70\), compared with the derivation’s looser \(+0.40\). Both give h29 the sixth bit. The bound is conditional, with no sampling interval, and can disappear when the two heads put different weight on truncated cuts. The held-out p3 read check requires an extra bridge from A6 to accumulated read prices. With independent snapshot injections and the reported p3 gates, it predicts h1/h29 read ratios of \(4.95\times10^{-4}/5.45\times10^{-3}\) at either width. The observed levels are 18–690 times smaller. Drop that bridge as a quantitative proxy. P3 does not resolve the same-adjoint A6 claim.

The existing number that distinguishes the two fitted read explanations would be \(P(\xi)/M\), or equivalently the denominator inflation after the matched diagonal and prefill terms are accounted for. It was never stored. The extreme positive tail also rules out applying either a suppression-only numerator correction or an inflation-only denominator correction uniformly across heads. For allocation, p2 supplies a stronger output-space account than a common layer multiplier on the state read: its single-head output contrast gets 34/35 3↔4 swap signs right, versus 22/35 for state read. The two JSD comparisons agree with both proxies on sign and therefore do not settle which transfers. E-0140 also finds that layer-scaled replay and Gramian alternatives lose to B with PW preserved. Those are empirical constraints on the cheaper proxies, while the proposed same-adjoint \(R\) remains unmeasured. [E-0139 p3](e139_p3.md) · [E-0139 p2](e139_p2.md) · [E-0140 p1](e140_p1.md)

The supplied research notes already credit STEPQuant and PACE with the lifetime-times-distortion and stationary accumulation relations, and LoReS with the conditions under which temporal cross terms vanish for conditionally unbiased rounding under fixed propagation. Under those assumptions, measuring the scalar lifetime identity would repeat a derivation. Deterministic PW, changing adjoint weights, and finite-window initialization are where those results leave an empirical question. Eq. 8 supplies the matched adjoint benchmark, and the queue-preserving comparisons supply the relevant empirical checks. [Research context](reading.md) · [SRP-1 derivation](srp1_derivation.md)

## 6. Can the four divergent heads be named before generation?

The supplied quantities cannot name \((19,14),(19,15),(22,16),(22,17)\) ex ante. P3 identifies them from realized replay. Mean decay, stuck counts, and squared errors omit the directional effect of a storage write. E-0142’s median 3,824× norm ratio is retrospective corroboration involving L22, mostly h16. Its accuracy contrast changes both carried state and subsequent write precision. E-0140 observes blowups even in its best queue-preserving JSD plan.

For a specified fixed-input horizon and norm threshold \(r_*\), the deciding scalar is cumulative **relative radial growth**, including the initial norm ratio. If \(Y_t\) is the actual logical state before storage and \(J_t\) is its storage residual, then

\[
\frac{\|Y_t+J_t\|^2}{\|Y_t\|^2}=1+2u_tc_t+u_t^2,\qquad
u_t=\frac{\|J_t\|}{\|Y_t\|},\quad
c_t=\frac{\langle Y_t,J_t\rangle}{\|Y_t\|\|J_t\|}.
\]

Let \(g_t=\|\widehat S_t\|/\|\widehat S_{t-1}\|\) include the model transition as well as this storage multiplier, and let \(g_t^{\rm ref}\) be the reference growth factor. For nonzero norms, blowup at any time up to \(T\) occurs exactly when
\(\max_{t\le T}\{\log r_0+\sum_{s\le t}\log(g_s/g_s^{\rm ref})\}>\log r_*\).
An ex-ante predictor needs that scalar or a bound that puts it on one side of the threshold, for the head, width, queue, scale, and reachable input path. For scale, \(r_0=1\) and sustained relative growth of about \(0.202\%\) per write would give 3,824× at 4,096 writes. This is the equivalent rate inferred from the endpoint. The stored facts contain no prospective bound on it. [E-0139 p3](e139_p3.md) · [E-0140 p1](e140_p1.md) · [E-0142 report](E-0142_report.md)

```analysis_note
settled: ["The p3 ratio is a ratio of accumulated read energies. The exact decomposition includes diagonal propagation, signed temporal cross terms, and signed prefill contributions. The stored totals admit both numerator suppression and denominator inflation.", "The same-adjoint allocation comparison reduces to a single signed contrast of four 4/6-bit re-injection prices. The conditional A5–A6 prediction and 2K Eq. 8 both give h29 the sixth bit. The pooled 2K/4K margins cannot identify a common decay without accounting for cut lengths.", "The four divergent heads are observed retrospectively. Ex-ante identification requires a head- and width-specific bound on cumulative relative radial growth."]
unknown: "The sign of the same-2K-adjoint re-injection swap contrast G29^R − G1^R for L21 h1/h29 at 4/6 bits."
cheapest_check: "The sufficient statistic is the signed contrast of the four weighted innovation sums on the existing p4 E cuts. A resolved negative contrast would select h1 for 6 bits and qualify the fixed swap for testing under the stated rule. A positive contrast retains the Eq. 8 choice, and a tie or unresolved sign does not qualify. The stored summaries cannot compute this contrast, and the current model supplies no pre-stated reversal."
not_worth_measuring: ["More aggregate 2/3-bit read ratios leave the numerator and denominator confounded and cannot give the 4/6-bit adjoint-weighted contrast.", "A 4K or unmatched 16K width swap changes the adjoint or cuts and cannot test replacement of the price at fixed 2K.", "A generation comparison of two prices that select the same plan cannot distinguish their width decisions."]
needs_derivation: "A general identification of adjoint-horizon decay with weighted error propagation through deterministic PW, and prospective bounds on relative radial growth over reachable codec states and inputs. The finite-window identities already follow by expansion."
predictions: [{model: "Numerator suppression with scalar diagonal propagation", quantity: "Replay-to-snapshot moment ratio", value: "2-bit fits about 0.0014 and 0.055 for h1 and h29, with no reported SE", held_out_fact: "Width invariance predicts 3-bit read ratios of 7.2e-7 and 3.0e-4 versus 1.9e-6 and 2.1e-4 measured."}, {model: "Coherent denominator with equal numerator moments", quantity: "Inflation over the independent diagonal", value: "2-bit fits about 690 and 18 for h1 and h29, both feasible in the scalar model, with no reported SE", held_out_fact: "Width invariance predicts a median 3-bit/2-bit read ratio of 1 versus 2.1 measured."}, {model: "A5–A6 geometric lifetime correction", quantity: "2K normalized re-injection swap margin", value: "At least about +0.70 under the complete-window and shared-decay assumptions, a conditional bound rather than a confidence interval", held_out_fact: "With the additional independent-injection read bridge, the p3 gate predictions exceed the measured named-cell ratios by 18–690x. The 4/6-bit same-adjoint margin is unmeasured."}]
```