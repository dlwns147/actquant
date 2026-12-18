### The transition-only bound is closed

Let \(\Phi_{t,s}=A_t\cdots A_{s+1}\), with \(\Phi_{t,t}=I\). Take the endpoint \(t_*\) of a 512-token window that attains the all-starts maximum \(\rho_{512}\). Each \(A_t\) is nonexpansive under STB-1’s gate and unit-key assumptions. For every \(0\le d\le511\), the full window factors into the length-\(d\) suffix and a nonexpansive earlier product. Hence
\[
\|\Phi_{t_*,t_*-d}\|_2\ge \rho_{512},\qquad
\max_{t\le4096}\sum_{s=1}^{t}\|\Phi_{t,s}\|_2
\ge512\,\rho_{512}.
\]
This is an exact inequality under nonexpansiveness. Using the reported numerical SVD maxima and the most favorable p1 injection ratio for each head gives:

| Head, width | Exact suffix-floor expression using reported inputs | Suffix floor | Floor after multiplying by \(J_{\max}/s_{\min}\) |
|---|---:|---:|---:|
| h1, 4 bit | \(512(0.9723632704600218)\) | 497.850 | 90.19 |
| h29, 4 bit | \(512(0.4858844494324894)\) | 248.773 | 30.72 |

Both floors exceed \(\sqrt{99}\simeq9.95\) even with the prefill term set to zero. Thus even the sum of the **individual exact suffix norms**, multiplied by the same global \(J_{\max}/s_{\min}\), misses the threshold. The floors apply to that bound, and the other widths have larger injection ratios. The h29 4-bit all-starts minimum \(K_T=122.49\) and half-stride minimum \(111.44\) are consistent with this obstruction. [p6 window data](/SSD/actquant_rloop/work/rloop/process/notes/1218-stb1cause/p6_win.json) · [p1 results](/SSD/actquant_rloop/work/rloop/process/notes/1218-stb1cause/p5.md)

### Repeated-key injection at every PW-S8 prefix

Fix the h29 GGA weights and the repeated unit key \(k\). Write \(\Pi=I-kk^\top\), \(b_i=\beta_i k\), and \(a_{u:v}=\prod_{l=u}^{v}a_l\), with empty products equal to one. The parallel multiplier is \(a_i(1-\beta_i)\), and \(\Pi A_i=a_i\Pi\).

At step \(i\), let \((P_{i,l},V_{i,l})\), \(0\le l<8\), be the reconstructed queue entries at the start of that step. The kernel forms the transformed key \(U_{i,l}\) in fp32 and stores \(R_{i,l}=F_8(U_{i,l})\), where \(F_8\) includes the implemented vector scale, rounding and saturation. It forms \(Z_i\) by subtracting the eight transformed old writes and the unrounded new write from the updated logical state, then adding back the rounded expiring write \(R_{i,0}V_{i,0}^{\top}\), in kernel order. The new old-state component is \(Q_4(Z_i)\). The next queue retains slots 1 through 7 with keys \(R_{i,l}\) and appends \((F_8(b_i),F_8(v_i))\).

With \(J_i=X_i-A_iX_{i-1}-b_iv_i^\top-d_i^{\rm ref}\), the projected injection is
\[
\begin{aligned}
\Pi J_i={}&
 \Pi[Q_4(Z_i)-Z_i]\\
 &+\sum_{l=0}^7(\Pi R_{i,l}-a_i\Pi P_{i,l})V_{i,l}^{\top}\\
 &+\Pi F_8(b_i)F_8(v_i)^\top+\Pi J_i^{\rm num}.
\end{aligned}
\]
Here \(Q_4\) uses the fixed h29 weights, binary16 row scales, the initial column scales and codes, the weighted column-scale refit, and the final rounded codes clipped to \([-7,7]\). \(J_i^{\rm num}\) is the residual of this decomposition against the actual logical update and includes the reference arithmetic correction. The formula is exact with that residual. In particular, \(\Pi b_i=0\) removes the ideal new write, while the rounded key and the transformed queue entries still appear. The empty prefill queue makes the old-write terms zero at the first update. No new write expires during the first eight updates. [STB-1 codec derivation](/SSD/actquant_rloop/work/rloop/process/notes/1218-stb1cause/stb1_derivation.md:121)

For **each \(j=1,\ldots,8\)** of a period starting at \(n\),
\[
\Pi E_{n+j}
=
\underbrace{a_{1:n+j}\Pi[Q_4(S_0)-S_0]}_{\text{prefill}}
+
\underbrace{a_{n+1:n+j}\sum_{i=1}^{n}a_{i+1:n}\Pi J_i}_{\text{earlier updates}}
+
\underbrace{\sum_{i=n+1}^{n+j}a_{i+1:n+j}\Pi J_i}_{\text{current period}}.
\]
The same expression with \(n=0\) covers the first period, and \(j=0\) gives the carried error. For a nonzero reference state, the decision at each prefix is exactly
\[
r_t^2=1+\frac{2\langle S_t,E_t\rangle+\|E_t\|_F^2}{\|S_t\|_F^2},
\qquad R_T=\max_{0\le t\le T}r_t .
\]
A bound on the orthogonal sum must therefore be combined with the parallel error and the reference norm to settle the 10× decision.

### What the admissible set and the existing measurements settle

For constant \(a\) and a coherent projected injection \(d\), the later-update contribution is \(d(1-a^t)/(1-a)\), tending to \(td\) at \(a=1\). It grows approximately linearly for \(t(1-a)\ll1\) and saturates at \(d/(1-a)\) for fixed \(a<1\). The prefill contribution scales separately as \(a^t\). Repeated keys leave the orthogonal space free of erase contraction. A cancellation condition that could help is a uniform bound on every weighted projected-injection prefix sum over reachable states, including the carries between periods. Zero average over eight steps would still leave the shorter prefixes, and unequal decay weights can leave a nonzero period carry.

A four-bit branch illustrates the mechanism the h29 condition would have to exclude. With unit GGA weights, take \(M\) to be an all-ones matrix with row one zero, \(k=e_1\), \(S_0=49M\), \(a=1-3\cdot2^{-14}\), and \(\beta=v=0\). The queue products vanish at every phase. The active rows have half scale 7 both at \(49M\) and at \(49aM\). At \(49aM\) both column-scale calculations round to 1, since \(a\) is above the lower half midpoint \(1-2^{-12}\), and the codes remain 7. Thus prefill is exact and each update restores \(49M\), giving \(\Pi J_i=49(1-a)M\) in exact reference arithmetic. The reference decays as \(49a^t M\), so \(r_t=a^{-t}\), approximately 2.12 at 4,096 and 20.1 at 16,384. The positive injection persists with fp32 reference rounding, whose per-step error is far smaller than the chosen decrement. This calculation uses unit weights. The supplied records give neither the fixed h29 weights nor a reachable-branch certificate for them, so the branch is a codec mechanism and the h29 decision rests on the absence of a verifiable prior constraint.

The p1 summaries cannot identify the weighted sum. Their injection statistic projects each \(J_i\) onto the local pre-storage state \(Y_i\). The radius at a common endpoint depends on projections onto \(\Phi_{t,i}^{\top}S_t\), as well as cross terms between injections and with \(E_0\). The larger GGA statistic identifies the largest measured local component. Its negative signed mean and the observed h29 4-bit \(R_{4096}=1.27\) are compatible with cancellation, weaker local injections, rotation of the reference direction, or combinations of these effects. The records contain one dependent trace and no trace-level SE. A two-SE resolution or a difference-of-noisy-values calculation has no estimable SE here. [p1 results](/SSD/actquant_rloop/work/rloop/process/notes/1218-stb1cause/p5.md) · [p2 interpretation](/SSD/actquant_rloop/work/rloop/process/notes/1218-stb1cause/reading_p2.md)

As a check using a recorded quantity outside the fit, the h29 all-starts 256-token maximum \(0.743921\) gives the deterministic prediction \(\rho_{512}\le0.743921^2\simeq0.55342\). The recorded 512-token maximum is \(0.485884\), within the bound. The p1 scalar fit gives the looser envelope \(\alpha^{512}\simeq0.9895\). Even at zero prefill error, the actual 512-token maximum would have to be at most about \(0.1574\) to remove the suffix-floor obstruction with the fitted injection ratio. Further refining a window fit cannot change that result. The coherent-injection and cancellation accounts have no separately identifiable drift or cancellation constant in these aggregates. [p6 window data](/SSD/actquant_rloop/work/rloop/process/notes/1218-stb1cause/p6_win.json)

The packet identifies LoReS’s deterministic propagation sum as the stronger existing account. Its conditional-unbiasedness result supplies cross-term cancellation under additional assumptions. PACE and STEPQuant supply lifetime-weighted error models under their respective assumptions. These results already explain decay weighting and why coherent and conditionally centered injections scale differently. They supply no verified cancellation premise for deterministic, state-dependent GGA+PW-S8. [STB-1 derivation](/SSD/actquant_rloop/work/rloop/process/notes/1218-stb1cause/stb1_derivation.md:23)

**Decision (b).** Close the STB-1 certification path. The admissible-set description supplies no verifiable h29 constraint that controls the projected injection across all prefixes. Keep Eq. 8 as the comparison baseline and use a new candidate for the state line. The decision requires no held-out replay.

```analysis_note
settled: ["Under nonexpansive transitions, the maximum exact suffix-norm sum is at least 512 times the all-starts 512-token maximum. With the p1 global injection ratios, the most favorable injection-bound floors are 90.19 for h1 and 30.72 for h29, both above sqrt(99) with zero prefill error.", "With a repeated unit key, every orthogonal PW-S8 prefix is a scalar-decayed prefill term plus a weighted sum of projected GGA, queue FP8, new-write FP8 and numerical injections. The eight-prefix identity is exact with the arithmetic residual retained.", "The supplied h29 aggregates do not identify the projected sum or justify a uniform restriction on reachable injection directions. Decision (b) closes this certification path and retains Eq. 8 as the comparison baseline."]
unknown: "The worst-case all-prefix relative radius for fixed h29 weights on a prospectively justified reachable input and codec-state set, with the weighted projected injection and prefill carry propagated separately."
cheapest_check: "A derivation from fixed h29 branch parameters and a prior reachable-state restriction. A verified bound of 2<S_t,E_t> + ||E_t||^2 <= 99||S_t||^2 at every prefix for a cell left undecided by the scalar bound would change the decision. The supplied records do not furnish that restriction."
not_worth_measuring: ["More transition norms with the same global J_max/s_min, because the exact suffix-sum floor already rules out the bound.", "A held-out replay or another local radial average, because neither establishes a uniform weighted projection bound for admissible paths."]
needs_derivation: "An implementation-faithful, reachable-state bound on all weighted injection prefixes for fixed h29 weights, including inter-period carry and reference norm, would be needed to reopen certification."
predictions: [{model: "Scalar contraction envelope", quantity: "h29 512-token maximum transition norm", value: "At most about 0.9895 from p1 alpha, conditional on the fitted trace maximum being applicable. No trace-level SE.", held_out_fact: "p6 reports 0.485884, within the bound."}, {model: "Windowed contraction envelope", quantity: "h29 512-token maximum transition norm", value: "At most 0.55342 from the all-starts 256-token maximum squared. Deterministic inequality conditional on the reported calibration maximum.", held_out_fact: "p6 reports 0.485884, within the bound, yet its suffix floor still exceeds the decision budget."}, {model: "Coherent projected injection on a four-bit rounding branch", quantity: "Relative radius with exact prefill and constant decay", value: "For the specified unit-weight construction, a^(-t), about 2.12 at 4096 and 20.1 at 16384. This is a branch calculation, with negligible fp32 correction at the stated margins.", held_out_fact: "The packet contains no measurement of this branch. The h29 calibration radius of 1.27 is from a different input and fixed weight setting."}]
```