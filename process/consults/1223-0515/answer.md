**1. Yes, generate O under the frozen rule.** Stage 5 explicitly anticipated that between-layer trades would remain unvalidated and committed to generation anyway. The observed allocation makes that risk substantial, but does not invalidate the gate. My confidence in O recovering accuracy is low. Its 4.7× improvement over DB7 in its own objective establishes little about downstream damage.

**2. For a subsequent attempt, use downstream predictive KL as the common unit.** For each head and width, measure the change in the reference model’s next-token distribution induced by its closed-loop quantization error, averaged over calibration positions. This accounts for residual scale, downstream amplification, attenuation and direction without verdict labels or fitted constants.

A cheaper approximation retains O within layers and estimates a layer conversion factor:

\[
w_\ell =
\frac{\sum_t D_{\mathrm{KL}}(p_t\Vert p_t^{(\ell)})}
{\sum_t\|\Delta o_{\ell,t}\|^2},
\qquad C_{\ell h b}=w_\ell O_{\ell h b}.
\]

Minimum measurement is a reference forward and one isolated perturbation per layer on matched calibration histories, using actual RSR errors at a prespecified width. This assumes downstream sensitivity transfers across heads and widths. Residual-RMS normalization alone corrects scale but leaves amplification unmeasured. The outside paper motivates investigation, not a numerical weight.

**3. This is a second attempt.** The limitation was documented before replay, and the allocation was subsequently observed. No verdict leakage is necessary for adaptive method selection. Preserve the original gate result, allocation and timestamp. If compute constraints dictate abandoning O, record Stage 5 as *passed CPU gate, withdrawn before verdict*, and preregister the replacement separately. Do not count O as an accuracy failure.

**4. Cheapest falsification:** Cross-fit a small set of equal-byte **between-layer** exchanges where O and corrected O disagree, deliberately covering layer 0 versus 21/23 and early versus middle layers. On held-out calibration histories, compare paired teacher-forced KL to the same high-precision reference, with both exchanged layers active and downstream computation live. Freeze exchange selection and decision rule before measurement. If corrected O loses the majority of disagreements, stop. Report uncertainty clustered by history.

This directly tests the assumption responsible for the proposed correction. Another within-layer exchange test cannot resolve it.