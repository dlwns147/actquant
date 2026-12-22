**Closed quantity.** Every existing method and failed attempt chooses bits per unit: width per head (HX1017, GGA, DP), per raw row (STEPQuant), per rotated row group (the question), or kept rank (E-0134, SPARE). The proposal below moves no bits.

## 1. Evidence

Published, opened this session (abstracts only unless noted):
- **LinQuant [2610.39418](https://arxiv.org/abs/2610.39418):** rotations and diagonal rescalings are invariances that "preserve the full-precision computation"; INT8/INT4 kernels on Qwen3.5, Nemotron-H and Kimi Linear. The abstract shows no per-row bits.
- **[2611.38968](https://arxiv.org/abs/2611.38968):** on Qwen3.5-4B "a 4-bit state costs about one nat"; 8-bit state is lossless only "with error feedback". The abstract does not define that feedback; a search summary says it targets updates smaller than the step.
- **KVTC [2511.01815](https://arxiv.org/abs/2511.01815), AATC [2608.14191](https://arxiv.org/abs/2608.14191):** transform coding with calibrated bit allocation on a KV cache, not on a state re-encoded every token.
- **Search** (query: noise-shaped / GPTQ-style / query-covariance state re-quantization): returned 2609.30950, 2609.38169, 2610.29545, 2610.39931, 2611.01864 and 2610.15139, titles and summaries only. None was reported to shape rounding error by read statistics.

Ours:
- **Where the damage is.** Removing 3.2 % of the per-write residual energy in the top-8 future-read directions recovers 87 % (MATH) and 97 % (JSON) of forced KL. Unread directions give −0.0000 and random ones −0.0013 (E-0185 `finding_exp1.md:14-18, 57`).
- **Timing.** Removal at the first write only gives nothing; it must happen at every write (`finding_exp1.md:31`).
- **It survives the codec.** Folding the correction through the real re-encode keeps 78 % of the full fold (`finding_exp1.md:27-28`).
- **Which basis.** The last-64-queries basis is null or harmful (`finding_exp1.md:39-41, 61-64`). Fixed calibrated bases capture 79-83 % of future read energy (`facts.md:6`). A predicted read covariance gives 53 / 46 % of the full effect, but with a dense correction (`facts.md:7`).
- **Bytes do not pay.** A 520 B per head sidecar funded by narrower heads lost: gain 0.014 against donor damage 0.021 KL (`facts.md:8`).
- **Later writes matter.** They lengthen Zebra answers by +1,422 [1,091, 1,743] tokens (`facts.md:2`).
- **Direction-blind rounding is closed.** Stochastic rounding and Weyl dither raised state error about 3x and lost (`tried.md:33, 37`).
- **Scorer warning.** Forced KL and read error have not predicted accuracy (`facts.md:12`).

## 2. Question, then gap

The question buys low read-direction error with bits. Two problems:
- **Cost.** Each halving of error on a rotated row costs 1 bit. Taking 8 of 128 rows from 2 to 6 bits costs +0.25 bit per value, paid by donor rows. That is the same trade the sidecar lost (`facts.md:8`), and rotated 2-bit rows have the scale problem of `facts.md:23`.
- **Readout.** A forced-KL win would not decide adoption (`facts.md:12`). A loss would not close the direction, because the error could be moved without bits.

**Better question:** at unchanged widths, bytes and decoder, can the encoder's rounding choice put each write's error outside the calibrated read subspace, and does that shorten and correct long generations?

**Gap** (an observation of ours that published accounts do not use): 3.2 % of residual energy carries 87-97 % of the forced damage, yet every state codec found in the search rounds each element independently, so that 3.2 % is produced by default. It is open whether a 2-bit grid has enough freedom to steer error at every re-encode. It is also open whether the inflated unread error returns through the 17-21 % of read energy outside a fixed basis, or through later writes.

**Gain:** at most exact-state minus incumbent, 92.4 − 83.8 = 8.6 pp (`facts.md:1`). The achievable share is unknown; the scorer's paired noise for this arm is unknown here.

**Cheapest settling measurement (M1):** offline replay on the 40 MATH + 15 JSON E-0185 histories with `ana185.py`, about 2-4 GPU-h scaled from E-0188's 4 GPU-h (`step2.md:15`).

## 3. Hypothesis

**H-shape.** Damage enters as per-write error inside a calibratable read subspace. With 128 rounding choices per value row against 8 constraints, a greedy encoder removes at least 70 % of ‖EU‖² at no more than 1.5x total ‖E‖².

Prediction for read error with isotropic E (source: the read-energy shares 0.8 / 0.2 of `facts.md:6`): relative read error = 0.8(1−ρ) + 0.2m, where ρ is the share removed in-basis and m the inflation outside it. At ρ = 0.7, m = 1.5 this is 0.54.

**Rival, H-grid.** Four levels with saturated elements leave too little freedom (ρ < 0.3), or the leak term 0.2m plus accumulation in unread directions cancels the gain. Xw = 0 was measured only at the uninflated level over 256 writes.

**M1 arms**, all at HX1017 + quad widths:
- R0: deployed.
- RSR: the rule below.
- RSR-rand: the same rule with a random orthonormal U. It has the same inflation and the same error-diffusion side effect.
- Dense fixed-basis removal: the ceiling.

**Readouts:** ρ, m, clip rate, the 0.54 prediction against measured read error, and dKL over 256 and 1,024 writes.

**Kills H-shape:** ρ < 0.3; or dKL(RSR) − dKL(RSR-rand) with CI including 0; or dKL shrinking from 256 to 1,024 writes.

## 4. Idea: read-shaped rounding (RSR)

**Wrong decision today.** Nearest and quad rounding choose each code alone, so the read-subspace component of the error is whatever falls out.

**Rule.** Per key head, a fixed table U ∈ R^{128×8}: the top-8 eigenvectors of the calibration read covariance E[qqᵀ]. It is 2 KB in fp16, shared by all requests (the allowance of `facts.md:24`). Per value row at each re-encode, with a ∈ R⁸ starting at 0, for key index j = 1..128:
1. Candidates are the two in-range grid levels around x_j on the unchanged (dithered) grid, with errors e in step units.
2. Choose the one minimising e² + λ‖a + e·u_j‖², where u_j is row j of U.
3. Update a ← a + e·u_j.

This is greedy minimisation of eᵀ(I + λUUᵀ)e. Codes, widths, scales, bytes and decoder are unchanged. λ is fixed once by M1 for all heads; λ = 0 is the incumbent.

**Concrete case.** Element x_j lies 0.4 step above the lower level. The accumulated projection along u_j is −0.5 step, and ‖u_j‖² = 8/128.
- Nearest takes e = −0.4: read-subspace term (−0.9)² · 0.0625 = 0.051.
- RSR takes e = +0.6 once λ > 4.0: read-subspace term (0.1)² · 0.0625 = 0.0006, at e² 0.36 instead of 0.16.

The incumbent leaves the error where E-0185 measured 87-97 % of the damage. RSR moves it where E-0185 measured none.

**Cost.**
- Per-sequence bytes: 0.
- Run time: about 20-25 multiply-adds per state element per write. This is my operation count, not a measurement; quad's hash is about 60 integer operations per element (`user_words.md:137`).
- Risk: the loop is sequential over 128 key columns, parallel over rows and heads. Measured tok/s against the unchanged codec and the 6,000 tok/s bar must be reported (G-97). A blocked variant (8 columns per step) is the fallback.

**Scores.**
- Incumbent: 83.8 on 634 items; exact state 92.4 (`facts.md:1`).
- RSR: unknown; run M1 first.
- Forced-KL ceiling: the 53 / 46 % of `facts.md:7`.
- Verdict: free generation on the 634 items at 6,997,856 B, reporting accuracy and tokens to `</think>`. Start with a paired slice of about 7 GPU-h, the E-0170 per-arm projection.

**Retires it:** the M1 kills; or accuracy and length CIs including 0 against HX1017 + quad; or RSR-rand matching RSR, in which case the gain is diffusion and not the read subspace.

**Nearest published, by decision.**
- [GPTQ 2210.17323](https://arxiv.org/abs/2210.17323) and [Lybrand-Saab 2010.15979](https://arxiv.org/abs/2010.15979) round weights sequentially so that the error is small under an input second moment, once and offline.
- Difference: RSR applies that decision online at every re-encode of a recurrent state, with the read covariance as the weight, to keep fresh error out of the directions the recurrence reads.
- 2611.38968's error feedback, as far as the abstract and search summary show, is not read-weighted. Its full text was not opened; open it before any novelty claim.

**Against `tried.md`.**
- E-0173 / E-0175 rounding was direction-blind and raised error everywhere. RSR raises it only where Xw measured zero effect.
- E-0188's sidecar spent bytes; RSR spends none.
- Q9 and M0 changed when writes commit; RSR does not.

## Sources
- Our records: `facts.md`; `tried.md`; `user_words.md`; `experiments/E-0185/results/finding_exp1.md`; `experiments/E-0188/step2.md`.
- [LinQuant 2610.39418](https://arxiv.org/abs/2610.39418)
- [Joint KV + state 2611.38968](https://arxiv.org/abs/2611.38968)
- [KVTC 2511.01815](https://arxiv.org/abs/2511.01815)
- [AATC 2608.14191](https://arxiv.org/abs/2608.14191)
- [GPTQ 2210.17323](https://arxiv.org/abs/2210.17323)
- [Lybrand-Saab 2010.15979](https://arxiv.org/abs/2010.15979)
- Search hits, not opened: [2609.30950](https://arxiv.org/pdf/2609.30950), [STEPQuant 2609.38169](https://arxiv.org/pdf/2609.38169), [PACE 2610.29545](https://arxiv.org/pdf/2610.29545), [GGA+PW 2610.39931](https://arxiv.org/pdf/2610.39931), [2611.01864](https://arxiv.org/pdf/2611.01864), [2610.15139](https://arxiv.org/pdf/2610.15139)
