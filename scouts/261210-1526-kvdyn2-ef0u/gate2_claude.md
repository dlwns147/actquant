I'm writing up the verdict now. All the papers I opened are already filed in `knowledge/literature`, so there's no searches block at the end.

# Gate 2: K2, the zero-byte subtractive-dither KV2 codec, alone and inside a progressive KV4→KV2 schedule

## Strongest case against

**1. The candidate's own rival has evidence behind it, from published work and from our records.**
- **Published:** arXiv:2611.38968 §7.1 replaced 4-bit KV quantization with Gaussian noise of equal RMS and lost about the same amount (+1.061 vs +1.105 nats). It concludes: *"for the KV cache only the error energy matters, as expected for errors that are committed once and read through a softmax"*. §4.2 adds: *"KV errors are independent across tokens and enter the output only through the attention weights of later queries."*
- **Ours, E-0079:** the KV2 damage is in the read. 2-bit reads of clean rows alone give an excess NLL of .0121, against .0122 for full KV2. Rows written at 2 bits and read at 4 bits give only .0022.
- **Published, on unbiasedness:** arXiv:2605.08114 tests trading extra variance for an unbiased inner product on K (the QJL stage of TurboQuant). At a fair bit budget it finds *"QKQV is consistently worse than KQV in KL divergence at every budget and distribution"*, because *"softmax amplifies [variance] nonlinearly via Jensen's inequality."* Dither is in that same unbiased-but-not-lower-variance corner.

**2. Error energy does not favour dither, and here dither is a little worse.** I derived this with KIVI's asymmetric min/max grid:
- **No overload:** the data spans [0, 3Δ] and the dither adds ±Δ/2, so the sum stays in [−Δ/2, 3.5Δ) and still rounds to the four levels.
- **Dither cost:** every element carries exactly Δ²/12 of error.
- **RTN cost:** about Δ²/12 for elements inside the range, but the group's minimum and maximum are reproduced exactly (2 of every g elements). On the bell-shaped values after the Hadamard rotation, RTN's error is somewhat below Δ²/12.

So the energy account predicts KV2-dither will equal KV2-RTN or do slightly worse.

**3. The "reread every step" mechanism does not tell the two codecs apart.**
- The dither offset is seeded by (layer, head, position, channel). The stored error is therefore fixed across decode steps, exactly as RTN's is.
- The only real difference is how the error relates to the input across rows and channels, not across time.
- A teacher-forced read already re-reads every row at every later query. It therefore captures the entire distinguishing mechanism, and the 20–25 GPU-h generation run is not needed to separate the two accounts.

**4. The comparator is too weak.**
- The WIN rule asks dither to beat *progressive-RTN*. That pits a codec against a schedule.
- The SealKV arm is included only "if implementable".
- A codec contribution has to beat the strongest 2-bit codec at matched bytes. Candidates are SealKV's offset removal, which the frontier lists as the rival account for the dense goal, or a rotation with MSE-optimal non-uniform levels such as OSCAR, Dual-QK or TurboQuant without the QJL stage.
- As written, progressive-dither beating progressive-RTN would count as a WIN while saying nothing about whether dither belongs in the codec menu.

**5. Novelty is real but thin.**
- I found no paper applying subtractive dither to the KV cache, which matches Codex's search of 2026-12-10.
- The nearest operation is TurboQuant's unbiased inner-product stage (arXiv:2504.19874). Its published and community verdict is negative: MSE-only beats it at equal bits.
- Internally, G-0090 (*"KV dither is not an independent copy"*) concerned a different mechanism, a self-noise nonlinearity index. This candidate states a new prediction (bias versus energy at 2 bits), so that revive condition is met and is not a blocker.

## What is still open

Whether the input-correlated part of RTN's error matters beyond its energy **at 2 bits**. §7.1 established "energy only" at KV4, where the error is far less tied to the input than with four levels. That gap is the one fact that could still favour dither. It can be measured without generation:

- **Measurement:** run KV2-RTN and KV2-dither on E-0079's 32 fixed traces, teacher-forced, and compare 8K excess NLL. Add an equal-RMS independent Gaussian arm as the §7.1 control at 2 bits. Cost is about 1–2 GPU-h. E-0079's interval half-width was about .003, which is precise enough to separate the outcomes.
- **If dither ≈ RTN (or worse):** the energy account holds at 2 bits. Dither is closed for KV and the generation run is not launched.
- **If dither is clearly lower:** run the generation test, with the strongest 2-bit codec as a mandatory arm rather than progressive-RTN as the bar.

**Contribution if it wins:** a zero-byte change to the codec cuts 2-bit KV damage in long reasoning by removing input-correlated rounding bias. That would contradict the published energy-only account for KV and reprice KV2 in every allocation. **If it loses:** energy-only is confirmed at 2 bits, and future gains on KV2 have to come from bytes (offsets or levels) or from scheduling, not from how values are rounded.

I rate the question **moderate**: a win changes a codec choice, not the allocator. The verdict is **PARK** on the cheap teacher-forced fact, and only if the generation design then makes the strongest 2-bit codec a required comparator.

```gate
gate:
- {id: "K2", verdict: PARK, class: moderate, pattern: "strawman-rival", parent: "", missing: "fact: at 2 bits, does KV2-dither's teacher-forced excess NLL fall below KV2-RTN's (and does an equal-RMS independent-noise control match RTN, as §7.1 found at KV4)?; cheapest measurement: E-0079's 32 fixed 4B traces at 8K, arms KV2-RTN / KV2-dither / KV2 equal-RMS Gaussian, ~1-2 GPU-h, no generation (the position-seeded dither error is fixed across decode steps like RTN's, so teacher forcing captures the whole distinguishing mechanism); if dither >= RTN - .003 -> REJECT, energy account holds at 2 bits, dither closed for KV, no 20-25 GPU-h run; if dither clearly lower (CI excludes 0) -> run the generation test with SealKV-style offset removal or a rotation + MSE-optimal 2-bit codec as a MANDATORY matched-byte arm (not progressive-RTN as the bar)", searched: "2026-12-10; 'dithered quantization KV cache LLM stochastic rounding 2-bit' (extended); 'subtractive dither KV cache quantization attention keys values'; 'TurboQuant unbiased inner product QJL residual KV cache MSE quantizer bias'; 'TurboQuant QJL stage hurts KV cache variance softmax MSE-only better'; internal grep dither|progressive|SealKV|C-0159|C-0160|G-0090", nearest: "arXiv:2611.38968 §7.1 'for the KV cache only the error energy matters, as expected for errors that are committed once and read through a softmax' (equal-RMS Gaussian +1.061 vs KV4 +1.105 nats) and §4.2; arXiv:2605.08114 abstract 'QKQV is consistently worse than KQV in KL divergence at every budget and distribution' (unbiased QJL on K loses to MSE-only via softmax/Jensen); arXiv:2504.19874 TurboQuant two-stage unbiased inner product; internal E-0079 done (KV2 damage is the read: clean rows read at 2 b .0121 of .0122); E-0078 done (progressive .433 vs static KV2 .325); C-0160 killed; G-0090 (different mechanism; revive_if met by the new bias-vs-energy prediction)", shown: "KV4: error energy alone explains the damage (noise control); unbiased but higher-variance inner-product estimators lose to MSE quantizers at equal bits; our KV2 damage is in the read, not inherited through written history; with KIVI asymmetric min/max, subtractive dither does not overload and has error exactly Δ²/12 per element vs RTN <= ~Δ²/12 (group min/max reproduced exactly), so the energy account predicts dither ≈ or slightly worse than RTN; no published subtractive KV dither", open: "whether input-correlated RTN error matters beyond energy at 2 bits (only 4 levels, error strongly tied to the input), measurable teacher-forced on E-0079 traces; then whether dither beats the strongest matched-byte 2-bit codec, not progressive-RTN", reason: "The rival (energy only) is backed by a published noise control at KV4, a published bias-vs-variance result on attention inner products and our E-0079 read-damage finding, and dither does not lower energy. The 'reread every decode step' mechanism does not distinguish dither from RTN, because the position-seeded dither error is fixed across steps just like RTN's, so a 1-2 GPU-h teacher-forced read decides the mechanism before any generation. As written, the WIN rule lets progressive-dither > progressive-RTN count as a codec win while the strongest 2-bit codec arm is optional (strawman comparator).", contribution: "If it wins: a zero-byte subtractive-dither change to 2-bit KV removes input-correlated rounding bias and cuts long-reasoning damage beyond what error energy predicts, contradicting the energy-only account of KV quantization and repricing KV2 in every allocator; if it loses: energy-only holds at 2 bits and KV2 gains must come from bytes or scheduling, not the rounding rule."}
```

Sources:
- [Joint KV-Cache and Recurrent-State Quantization (arXiv:2611.38968)](https://arxiv.org/html/2611.38968v1)
- [Statistical Inference and Quality Measures of KV Cache Quantisations Inspired by TurboQuant (arXiv:2605.08114)](https://arxiv.org/abs/2605.08114)
- [TurboQuant (arXiv:2504.19874)](https://arxiv.org/html/2504.19874v1)
- [llama.cpp TurboQuant discussion](https://github.com/ggml-org/llama.cpp/discussions/20969)
- [Dual-QK](https://arxiv.org/pdf/2610.09827) · [OSCAR](https://arxiv.org/pdf/2605.17757) · [RotateKV](https://arxiv.org/pdf/2501.16383) · [KIVI](https://arxiv.org/html/2402.02750.pdf) · [SQuat](https://arxiv.org/html/2503.24358v2) · [KVLinC](https://arxiv.org/html/2510.05373v1)
