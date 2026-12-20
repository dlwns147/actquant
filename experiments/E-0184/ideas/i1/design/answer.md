## Measure whether the state loses the prompt or corrupts subsequent reasoning

**Closed quantity.** Existing methods assign each head a width \(b_h\) by pricing the error of its entire recurrent state. Even the proposed replay and suffix-sensitivity costs retain this representation. The open design question is whether the state should represent retained prompt information separately from subsequent writes.

**Possible gain unknown.** E-0176 attributes 0.95 [0.78, 1.14] of the MATH excess caps and 0.91 [0.82, 0.99] on ZebraLogic to state quantization under DB7. Neither number establishes what remains recoverable under HX1017 + quad, which scored 77.8% and 85.9% respectively in E-0173.

Two incumbent records illustrate the distinction.

- `mathtrain|number_theory|434` capped at 16,384 tokens under seed 162001 and answered correctly at 13,850 under 162002. The prompt has just 57 tokens.
- `zebra|e169-2x6-191`, seed 162002, produced a parseable answer after 14,391 tokens with 10 of 12 cells correct. A stopping repair alone cannot correct that recorded answer.

Neither establishes which state component failed.

### Measurement — transplant the surviving prompt contribution

Use the affine form of a GDN head update, with orientation chosen so keys act on the left,

\[
S_t=A_tS_{t-1}+B_t,\qquad
A_t=\alpha_t(I-\beta_t k_tk_t^\top).
\]

At the last prompt token \(p\), take the effective FP32 state \(F_p\) and decoded incumbent state \(Q_p\), including pending PW contributions. Drive a local FP32 shadow with exactly the incumbent's subsequent keys, values and gates. At every decode step maintain

\[
E_t=F_t-Q_t,\qquad
P_p=F_p-Q_p,\quad P_t=A_tP_{t-1},
\qquad D_t=E_t-P_t.
\]

This identity separates surviving prompt-boundary error from errors introduced during decode, conditional on the same realized inputs. It makes no independence assumption and does not decompose task loss. If prefill stores an exact state, \(P_p=0\) immediately rules out this particular source. Later damage to prompt information still belongs to \(D_t\).

For ZebraLogic, additionally track the surviving contribution \(R_t\) of writes belonging to explicit puzzle clues. Initialize at zero, apply the same recurrence, and include \(B_t\) only at clue tokens. Project \(D_t\) onto the key-space column span of \(R_t\) using an FP32 SVD with the standard numerical-rank tolerance. Record rank. A full-rank projection is uninformative.

**Intervention.** On identical incumbent token histories, capture the first sampled-token disagreement between ordinary readout and readout corrected by \(E_t\), using identical sampling random numbers. At that position inject, separately, \(P_t\), \(D_t\), projected \(D_t\), its complement, and full \(E_t\) into the recurrent read before output normalization. Keep stored codes and queues unchanged. Record per-head read changes, layer, token, logits, sampled token and whether the correction changes a stop decision. Use an equal-rank random subspace with matched read-correction norm as the specificity control.

Then allow each corrected branch to generate freely from that single intervention with identical remaining random streams. Include the unchanged branch. Score the original full-length task, cap status and Zebra cell accuracy. First disagreement is a localization device only, addressing the failure of G-0057.

### Cheapest decisive test

Use 64 randomly drawn existing diagnostic items per task, one seed, retaining the 16,384 cap. Include the two named cases separately for inspection. Replay histories once and fork only where sampled tokens differ. Deduplicate identical continuations. A seven-branch ceiling is 14.68 million generated tokens before shared-prefix savings. At 1,000 aggregate tok/s that is 4.1 GPU-hours of generation, excluding shadow replay and instrumentation. Time one item first and reproject against the 64 GPU-hour limit. These are diagnostic FP32 shadows with no deployment claim.

Report paired accuracy changes and item-bootstrap intervals. Also report the fraction of incumbent failures rescued by **any** tested correction, an empirical oracle ceiling for this intervention family. Estimate scorer noise from paired discordance \(d\), approximately \(100\sqrt{d/64}\) percentage points per task. With zero recoveries the one-sided 95% upper bound on unconditional recoveries is 4.6 points.

### Decision

If clue-aligned correction rescues accuracy beyond the matched random control and its complement, derive a per-head width cost from the survival of overwritten prompt-write directions under the actual codec. If decode correction wins without clue specificity, abandon separate prompt storage and model decode-induced corruption instead. If even the intervention oracle cannot resolve useful gain, retire the single-read repair hypothesis. Continuous or earlier damage remains open.

The closest precedent is [causal tracing of factual recall in Mamba](https://openreview.net/pdf/2dd1ffea1146a04fefbc3e7ae1f51f42c3a6c442.pdf). Here the transplanted quantity is a transported codec-error component under identical realized GDN inputs.

**Prediction.** Incumbent accuracy is recorded above. Recoverable accuracy is unknown. No equal-byte representation change is justified until this measurement identifies a component worth protecting.