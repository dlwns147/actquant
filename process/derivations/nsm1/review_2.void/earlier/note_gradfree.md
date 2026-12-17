A forward-only score can measure how much state error reaches a head’s reads over a long trace. The open question is whether that score, calibrated on a short window, preserves the cross-layer precision exchanges that matter under K3. The existing results rule out treating KV condition as a common multiplier on measured prices. They do not bound the error of a head-specific multiplier fitted and used under K3.

### 1. The quantity

Fix the W4 model, reference continuations, KV setting \(c\), codec, write cadence, and scored reads through \(T\). For head \(h\) at width \(w\), let \(\xi_s\) be its state residual injected after the read at write event \(s\). The head and width indices are suppressed below. Let \(P(r,s)=I\otimes\Phi(r,s)\) propagate a vectorized state error, \(U_r\) map it into the read at \(r\), \(D_{t,r}=\partial z_t/\partial o_r\) map that read into the logits at \(t\), and \(\mathcal F_t=\operatorname{diag}(q_t)-q_tq_t^\top\). With the head inputs fixed on the reference path,

\[
G_{t,s}=\mathcal F_t^{1/2}\sum_{r=s+1}^{t}D_{t,r}U_rP(r,s),\qquad
C^{\mathrm{JS},(2)}_{h,w,c}(T)
=\frac18\,\mathbb E\sum_{t\le T}\left\|\sum_{s<t}G_{t,s}\xi_s\right\|^2 .
\]

This is the exact quadratic term for summed JSD on the specified continuations. The corresponding KL coefficient is \(1/2\). Actual JSD also has a Taylor remainder. Using reference-path residuals in place of codec-trajectory residuals adds a separate approximation. The downstream sum includes earlier reads that can affect later logits through downstream state or KV. The square retains signed cross terms between writes. [LHT-1 derivation](lht1_derivation.md)

With \(e_{t,s}=U_tP(t,s)\xi_s\), the proposed score in quadratic JSD units is

\[
P_{h,w,c}(T)=\frac{f_h}{8}R_{h,w,c}(T),\qquad
R_{h,w,c}(T)=\mathbb E\sum_{t\le T}\sum_{s<t}\|e_{t,s}\|^2 .
\]

It keeps the direction of each residual relative to the transition and read. It drops downstream paths from earlier reads, replaces \(D_{t,t}^{\top}\mathcal F_tD_{t,t}\) by the time-stationary scalar metric \(f_h I\), and drops cross-write terms. A GPTQ/OBQ-style local reconstruction Gram can retain direction within the local metric while omitting downstream sensitivity. A Fisher diagonal retains sensitivity coordinate by coordinate but drops off-diagonal interactions in the chosen coordinates. A head-level trace also averages over directions. An AWQ-style magnitude score alone omits both the residual’s alignment with the read and its subsequent propagation. All these choices can change cross-layer rankings. Only a common positive multiplier across all compared prices preserves every ranking and equal-byte exchange. Even a time-stationary \(f_h\) can rerank heads if it varies by head. [Task](task.md), [LHT-1 derivation](lht1_derivation.md)

### 2. Identifiability

For a given head, width, length, cadence, and KV setting with \(R>0\), one matched JSD total identifies one effective multiplier \(8C^{\mathrm{JS}}/R\). It combines directional downstream sensitivity, omitted paths, signed cross-write effects, and finite-width error. A short-window multiplier therefore supplies one observation for an aggregate whose long-window value is unknown. Forward output norms alone do not identify the derivative metric. Even several long JSD totals cannot distinguish those mechanisms without additional structure. The proposed factorization is testable through whether the fitted multiplier transfers to the relevant widths and exchanges, even though its components are underidentified.

The 192 completed p76 width-2 cells cited in the task can test the score on layers 0–5 if the matching residuals and read records are available. They cannot determine a width increment in layers 10–17 or adjudicate an early-to-middle-layer exchange. The reported whole-plan JSD totals combine many head changes. They do not recover those missing prices. [Task](task.md), [p76](p76.md)

### 3. Signal against noise

For two prices measured on the same traces, the relevant uncertainty is the SE of the **paired difference**. It includes their covariance. In p76’s 20-cell check, individual trace-level SEs were 4–8% of price. For two comparably sized, independent estimates at that precision, a two-SE gap would be roughly 11–23% of a typical price. That is an approximation for independent estimates, not an uncertainty estimate for a matched exchange. P76’s actual paired width contrasts show both regimes. The sampled heads in layers 6, 12, and 18 had width-step \(z\) scores of about 6–26, while the layer-0 width-3 to width-2 contrast was only \(z=-1.3\). A precisely measured absolute price can still yield an unresolved marginal price. [p76](p76.md)

P73’s early-band K3 change of \(-508\pm242\) in units of \(10^{-6}\) is about 2.1 SE, and its early width-4 subtraction reaches the noise floor. The same-byte placement gain of \(17.9\pm2.2\) percentage points is about 8.1 SE. The placement result resolves the plan-level effect much more clearly than the cell differences resolve its size by head and width. The reported SEs do not imply a token length for a two-SE exchange decision because nested positions share traces and the exchange’s paired variance is unreported. [p73](p73.md)

### 4. Limits, scaling, and cost

With a write every token, full scoring, position-stationary lag energy \(K(\ell)\), and zero expected cross-write terms, the quadratic price after removing the initial-state contribution is exactly proportional to \(\sum_{\ell<T}(T-\ell)K(\ell)\). Sparse writes and masked reads replace \(T-\ell\) by the count of eligible write–read pairs at that lag. For a geometric lag kernel of lifetime \(\tau\), the price grows approximately as \(T^2\) for \(T\ll\tau\) and linearly for \(T\gg\tau\). Signed cross-write terms or position-dependent sensitivity can change this scaling. A short window can miss head-specific tails, and lengthening the local reconstruction trace still leaves downstream sensitivity unmeasured. A cadence correction by write density also requires comparable residuals. P76’s chunked replay resets the PW queue, so its residuals need not match tokenwise decode. At high precision the quadratic price tends to zero as residuals shrink, although the replay can hit a numerical floor. At low precision the Taylor and trajectory errors can exceed a width increment. [LHT-1 derivation](lht1_derivation.md), [p76](p76.md)

| Route | Cost and coverage |
|---|---|
| Local forward reconstruction | One shared reference forward or cached trace, plus local codec residuals and recurrence work for the candidate heads and widths. Explicit write–read pairs take quadratic work in trace length. The same diagonal-write sum can be accumulated in one pass by propagating the sum of state-error outer products and adding each new residual after its read. This is exact for the stated local proxy. |
| Short-calibrated proxy | The same local work plus one shared short full-model backward if calibration uses an adjoint. Output-norm calibration avoids that backward and supplies a heuristic scale. Either version still needs a transfer check. |
| K1 length-resolved adjoint | A shared reference forward and a full-horizon backward per Fisher projection and length mask scored separately. One projection can serve all heads and widths. Checkpointing trades activation memory for recomputation. Independent centered pseudo-label projections give the full quadratic price in expectation, with projection noise at finite sample size. |
| K2 cap-probability adjoint | Cost depends on the cap estimator and trajectories it uses. The supplied records give no runtime estimate. A fixed-continuation JSD score does not identify free-generation cap probability. |
| Direct JSD replay | Forward-only and directly scores the replayed intervention. P76 reports about 75 seconds per single-head/width cell, about 16.4 GPU-hours for the full width-2 grid, and about 49 additional GPU-hours for three more full grids. A single paired plan exchange avoids that grid. |

### 5. What the existing comparisons separate

- **Persistence versus downstream weighting.** P29’s group-level correlation with gate memory is \(0.93\) for Eq. 8 at both widths 4 and 8, versus \(0.85\) and \(0.18\) for JSD. Eq. 8 partly incorporates attenuation by construction. These correlations support retaining future exposure but supply no head-level bound on \(f_h\). P76’s H7–DB7 gap changes from \(-0.23\times10^{-3}\) at 0–2K to \(+1.81\times10^{-3}\) at 8–16K. That separates short- from long-position plan pricing on these traces. It does not separate persistence from downstream sensitivity, residual changes, or interactions. [p29](p29.md), [p76](p76.md)
- **KV condition versus cadence.** P73’s stride-only change moves the middle-to-early cost ratio by \(1.37\times\) at width 2 and \(1.07\times\) at width 3. The K3-only change moves it by \(4.7\times\) and \(10.0\times\), respectively. This rules out a common KV rescaling of those observed costs. P73 subtracts the KV-only JSD to a shared teacher, so the contrast can include a signed state–KV interaction and finite-perturbation effects. It does not measure the change in the downstream Fisher alone or bound time variation of \(f_h\) within K3. [p73](p73.md)

The smallest decision check is one preselected, equal-byte precision exchange between early heads and layers 10–17 at the actual candidate widths, where the short-calibrated proxy and the incumbent price favor opposite plans. Reuse matched long K3 cells if they already score that exchange. Otherwise use paired replay of the two plans on the existing p76 continuations, with the same reference, cadence, and read mask. Define \(\Delta=\mathrm{JSD}(\text{incumbent-favored})-\mathrm{JSD}(\text{proxy-favored})\) and evaluate its paired trace-level interval. A positive lower bound favors the proxy for that exchange in the scored harness. A negative upper bound favors the incumbent. An interval spanning zero leaves the choice unresolved. The supplied records do not establish that the necessary matched plan pair is already scored. This check adjudicates the JSD pricing decision. Using the result for K2’s cap objective would require a separate link to cap probability.

```analysis_note
settled: ["The exact fixed-prefix quadratic price keeps downstream time paths and signed cross-write terms. Local read reconstruction keeps transition and read alignment while dropping those terms and using a scalar downstream metric.", "A common positive scale preserves rankings. Head-dependent scales, direction, finite horizon, and KV condition can change them. P73 rules out a common KV rescaling of its observed prices, and no supplied fact bounds short-to-long scale transfer within K3."]
unknown: "The signed long-K3 paired JSD advantage of the proxy-favored equal-byte exchange over the incumbent-favored exchange at the disputed cross-layer margin."
cheapest_check: "Use existing matched scores for one preselected exchange if available, or score its two plans on the existing long traces. A paired interval entirely above zero favors the proxy for that exchange, and an interval entirely below zero favors the incumbent."
not_worth_measuring: ["A full width-2 grid alone cannot identify the marginal width exchanges in layers 10–17.", "Another short-window total, output-norm calibration, or gate-memory correlation alone cannot establish transfer to the decisive long-K3 exchange.", "Changing cadence alone cannot identify the KV effect or validate the scalar downstream approximation."]
needs_derivation: "A general replacement guarantee requires a bound on the omitted quadratic terms, finite-width and trajectory errors, and scale transfer relative to exchange margins. Extending the guarantee to K2 also requires a link to cap probability."
```