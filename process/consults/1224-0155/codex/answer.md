### 1. What DB7 establishes

DB7 has **two separable liabilities**. Its mean \(a\) pattern forgoes HX1017’s 5.8-point closure benefit. Beyond that, its cured codec loses 10.8 points against its own \(a\)-only law. The latter discrepancy is plan-dependent. HX1017’s corresponding discrepancy is small, though equivalence is unproven.

The full law’s apparent success on DB7 is misleading. Removing \(b,c\) gains 9.0 points in law and loses 0.6 in codec. Agreement before intervention conceals disagreement about causation.

Ranked explanations for the cured discrepancy:

1. **Structured residual write error**, particularly in two-bit heads. Clipping and rounding perturb specific stored associations. Errors can persist, correlate across writes, and repeatedly enter future reads.
2. **Variable drift.** Actual \(a\) varies with token, state, channel and clipping severity. Its conditional mean on important writes or long generated trajectories may differ substantially from the fitted head mean.
3. **Residual \(b,c\) distortion.** Correction may cancel average attenuation while leaving conditional bias, coefficient fluctuations and interactions with clipping. Check whether correction also changes \(a\).
4. **Unstructured diffusion.** Plausible given the energy, but HX1017 makes energy alone unconvincing.
5. Numerical implementation differences and sampling uncertainty.

These categories overlap. Scale selection, discrete representability and recurrent feedback generate the first four. Different generated histories amplify them. The reported contrast identifies their joint effect, not noise specifically.

### 2. Cheapest decisive test

One free DB7 arm, approximately 1.7 GPU-h. **Replace only cured two-bit writes with their deterministic \(a\)-only law**, retaining the same head assignments and all higher-bit cured writes.

Predict closure near 44%, accuracy near 21%, and shorter generations if two-bit residuals dominate. Closure remaining near 33%, with a paired interval excluding recovery of half the gap, kills that localization. Intermediate recovery warrants the reciprocal arm.

This identifies the responsible precision class under intervention. To distinguish mechanisms, next retain each actual two-bit write’s fitted instantaneous coefficients while discarding its orthogonal residual. Recovery implicates residual geometry. Failure implicates fluctuating or conditional drift. White noise alone cannot resolve this distinction.

### 3. Why forgetting can help

A head may retrieve obsolete associations that compete with recent relevant ones. Another may need old evidence, or already erase it through gates and key updates. DB7’s null aggregate could hide cancellation.

First measure **signed age-resolved read contributions** on recorded reasoning. Propagate historical writes through subsequent actual transition matrices, bin by age, and measure their projected alignment with recent reads. Look for persistent competing old contributions in HX1017’s two-bit heads. Also compute the exact counterfactual read change under \(a\) on fixed records. Mean gate lifetime misses key-selective erasure. Alignment is a screening proxy for usefulness.

### 4. One account

A common candidate is task-sensitive memory filtering plus structured perturbation:

\[
S'_t=(A_t+\bar a I+\bar b D_t)S'_{t-1}
 +(1+\bar c)W_t+r_t,\qquad D_t=A_t-I.
\]

Here \(r_t\) includes conditional drift and residual error. Its downstream effect depends on future transition products, queries, output projections and the evolving text.

This accommodates beneficial forgetting, DB7’s early damage and W5S’s late failure. Crucially, W5S’s codec **beats** its full law by 14 closure points. Any account treating residuals as universally harmful fails. The equation is a common hypothesis, not an independently predictive explanation yet.

```
DB7 SOURCE  Suspect structured two-bit residuals beyond mean forgetting.
TEST        Substitute a-only writes at DB7’s existing two-bit heads.
KILL        Paired recovery excludes half the 10.8-point deficit.
ONE ACCOUNT Task-sensitive forgetting plus signed, state-dependent residual effects.
```