## 1. What is established

The strongest result is **a causal effect of restoring update transmission at fixed storage**, substantially explaining the closing gap. The probe removes 11.7 of 16.5 points and recovers 91% of W5S’s forced-text deficit, without reducing one-write noise energy.

The evidence for explaining the *right* gap is weaker. Its estimated reduction includes zero. W5S also gains 9.1 points of finished-wrong answers. Closing and solving deserve separate mechanisms.

Decay alone looks insufficient here. Wait for \(c\)-only before claiming interaction. The failed \(a\) correction does not establish that old-state leakage is harmless.

My biggest confound is **beneficial distortion of the model’s forgetting timescale**. The probe simultaneously repairs attenuation and introduces overshoot. Unchanged noise energy also leaves temporal correlation and read-direction covariance uncontrolled.

## 2. Why above exact?

Three rivals predict different behavior.

- Excess forgetting helps terminate unproductive reasoning. The 2-bit residual \(b>0\), possibly combined with \(a<0\), implements useful inference-time dynamics.
- Quantization noise disrupts repetitive trajectories or changes exploration.
- The apparent advantage depends on censoring at 16K, sampling variation or calibration selection.

**Cheapest discriminating experiment:** on 100 identical exact-written prefixes, replay exact recurrence with HX1017-probe’s measured per-head residual gains \(a,b,c\), without quantization noise. Keep KV, inputs and head identities fixed. Compare against existing exact and HX1017-probe forced reads. Measure paired close-token log odds, answer-token likelihood and repetition-exit margins. Approximately 0.2 GPU-h for the added arm.

If gain-only reproduces the advantage, noise is unnecessary for that effect. If it reproduces none despite verified gains, reject the measured linear drift as sufficient. Intermediate recovery suggests a mixture or missing nonlinearities. This test cannot establish free-running accuracy. Confirm a positive result with one paired free arm and report right-versus-budget curves, clustering uncertainty by prompt.

DB7’s zero-overshoot probe is informative but changes head identities, so it cannot isolate overshoot.

## 3. Predicting lost updates

For an old value on a fixed grid, step \(s\), intended total increment \(d=D+W\), nearest rounding transmits

\[
T(d)=s\,\operatorname{round}(d/s).
\]

The energy-projected lost share is

\[
L=1-\frac{\mathbb E[dT(d)]}{\mathbb E[d^2]}.
\]

For Gaussian increments of standard deviation \(\sigma\), integration over rounding thresholds gives

\[
L=1-\frac{s}{\sigma}
\sum_{j\in\mathbb Z}\phi((j+1/2)s/\sigma).
\]

This predicts severe attenuation for small \(\sigma/s\). Counting sub-half-step events alone misses overshooting threshold crossings.

For the actual codec, use empirical increments and replay its precise thresholds, phase, shaping feedback, clipping and scale changes. Predict decoded error \(e\) from pre-round records. With \(X=[M,D,W]\), predict

\[
(\hat a,\hat b,\hat c)^\top=(X^\top X)^{-1}X^\top e.
\]

This projection separates correlated components where identifiable. Uniform independent phase gives unbiased transmission absent clipping. Fixed phase need not.

Freeze the predictor before examining DB7 outputs. Predict signed coefficients by head, width and time window, including probe overshoot, from input records alone. Reject systematic discrepancies beyond text-bootstrap uncertainty. Exact codec replay checks implementation. Predicting later windows from earlier phase distributions tests the mechanism.

## 4. Repair and novelty

Try **joint threshold-aware gain inversion**. On unlabeled traces, solve for bounded decay and write multipliers minimizing predicted transmitted-gain error jointly, conditional on normalized update size and phase distribution. Preserve the old-state coefficient, penalize variance inflation and disable compensation where transmission is already unbiased.

The strongest matched baseline is fresh stochastic rounding on both components, with identical widths and scales. Also test [scale-carried decay](https://arxiv.org/abs/2612.29580). [Low-rank bypass](https://arxiv.org/abs/2610.15709) requires explicit memory accounting.

The candidate contribution is deterministic joint inversion under shaped low-bit rounding. Update preservation itself is published. Novelty remains unverified.

## 5. Benchmark-free width cost

On generic text, propagate each candidate head’s measured error sequence through its actual recurrence:

\[
E_t=A_tE_{t-1}+e_t,\qquad
C_h(w)=\mathbb E\|P_h(q_t^\top E_t)\|^2,
\]

where \(P_h\) includes downstream output projection. Preserve coherent drift and temporal covariance. Compute separate deployed and repaired costs.

I would predict HX1017 beats W5S before repair. DB7’s position is unidentified from head counts because dither reduces update loss while leakage increases. Blindly rank all three before seeing DB7’s result.

```
ESTABLISHED  Joint gain correction substantially closes the termination gap.
NEXT EXPERIMENT  Inject measured HX1017 residual gains into exact recurrence.
KILL CONDITION  Verified gain injection fails to reproduce the forced-read advantage.
NEW OR NOT  Joint threshold inversion is a candidate contribution, novelty unverified.
```