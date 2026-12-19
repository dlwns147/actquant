## B1
- name: R1 — Deferred old-state transformation
- cause: C1. Rewriting retained information introduces fresh error. Zebra replay at write 63 worsened from 0.3155 to 0.3178.
- objective: Halve dense requantizations while representing the intervening old-state transformation with its exact algebraic rank before FP8 storage.
- changed_choice: Two-bit heads only. Use ordinary quad prefill. At first decode fold the three oldest of eight pure writes, append the current write and encode, leaving six. Thereafter alternate deferred and materializing steps as described above. FP8-encode each temporary vector with existing enc8. On materialization reconstruct the deferred correction before applying A, transform all seven pure writes, fold two oldest, append current, and retain six. Advance quad phase only on dense encodes. Other heads unchanged.
- incumbent_choice: Quad transforms and re-encodes the old matrix every decode step, retaining eight pure writes.
- example: Over the recorded 512-write replay, starting with the initialization step, quad performs 512 matrix encodes per head. R1 performs 256 and leaves six persistent pure writes instead of eight.
- predicted: 72 ± 5 / 79 ± 5. Quad forecast plus 2/5 pp, assuming roughly two thirds of the tentative 7.35 pp churn loss is recoverable.
- rival_predicts: 68 ± 5 / 74 ± 5 if shortened pure-write retention outweighs avoided rewrites. Quad 70 ± 5 / 74 ± 5.
- falsifier: Retire if forced replay fails to reduce early readout error and the paired upper 95% bound excludes a 2 pp Zebra gain over quad.
- control: Six-slot pure-write queue with ordinary per-token quad, forecast 69 ± 5 / 73 ± 5.
- nearest_method: PACE, arXiv 2610.29545, and unrun S1 B1. Preserve the rolling pure-write queue and defer a factored old-state transformation.
- cost: Estimated 3 engineering days and 20 GPU-h including scoring. Zero added persistent bytes. About 44 versus 60 dither integer operations per element per token, one extra correction outer product per pair, half as many fits. Estimated 3200–4200 tok/s.

## B2
- name: R2 — Phase-independent reconstruction
- cause: C2. Clipped subtractive decoding contracts normalized endpoints from magnitude 3 to an expected 2.75 under uniform phases.
- objective: Reconstruct both saturation endpoints exactly and preserve the interior mean under uniform phase.
- changed_choice: Keep quad phase, fit, code selection and packing unchanged. Decode as rf times c times signed level z, with zero for zero scale. Apply identically in prefill and decode. Preserve PW-S8 and all other widths.
- incumbent_choice: Quad decodes scale times clamp(z minus twice the phase, -3, 3).
- example: At the recorded initial phase -0.5 and normalized input -3, both store -3. Quad reconstructs -2. R2 reconstructs -3.
- predicted: 69 ± 5 / 76.5 ± 5. Quad forecast plus the tentative 2.45 pp endpoint recovery on Zebra, minus 1 pp MATH for interior variance.
- rival_predicts: 65 ± 6 / 72 ± 6 if interior diffusion dominates. Quad 70 ± 5 / 74 ± 5.
- falsifier: Retire on divergent forced replay, or if the paired upper 95% bound excludes a 2 pp Zebra gain over quad.
- control: Same direct decoder with the existing iid encoder, forecast 67 ± 5 / 74 ± 5.
- nearest_method: Lost in Rounding, arXiv 2611.12127. Uses fixed two-bit reconstruction levels with the existing quadratic encoder instead of bf16 stochastic rounding.
- cost: Estimated 1 engineering day and 14 GPU-h including scoring. Zero added persistent bytes. Remove approximately 28 of 60 integer operations per element per token and all decoder phase arithmetic. Estimated 3100–3700 tok/s.
