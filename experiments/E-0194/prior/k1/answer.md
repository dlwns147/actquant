```text
PARTLY

Published work establishes that head decay predicts precision sensitivity without task accuracy, and that faster forgetting can improve measured accuracy mainly through finishing. What remains is whether these explain HX1017’s particular low-bit allocation, including which heads benefit from forgetting versus require preserved memory. This matters because rounding can suppress forgetting as well as destroy information.

Closest work, opened

[Cannot Forget, Cannot Stop](https://arxiv.org/pdf/2612.29580), December 2026, Table 1, Appendices D–E. Predict stalled updates from decay, rank heads, preserve the slowest 10% in FP32. Qwen3.5-9B excess budget hits fall from 21.4 to 2.6 points versus 21.7 for random protection. Artificially shortening slow-head memory raises accuracy 7.5 points. Tests 16-bit rounding, not HX1017.

[Forget Faster, Think Shorter](https://arxiv.org/pdf/2611.40077), November 2026, Table 1, Appendix D. Double every head’s decay rate. Qwen3.5-2B MATH-Dev gains 9.5 points while finished-answer accuracy falls from 97.8% to 95.0%. At 81,920 tokens, shorter reasoning persists without detected accuracy gains. Finished subsets differ, so improved solving remains unproven.

[DAMP](https://arxiv.org/pdf/2608.27513), August 2026, Figure 2, Appendix D. Calibrate effective decay, protect persistent components, quantize the remainder. GDN head rankings correlate 0.998–0.999 across domains. Establishes accuracy-free sensitivity ranking, not signed benefits of forgetting.

Strongest direct comparator

[GGA+PW](https://arxiv.org/pdf/2610.39931), October 2026, Equation 8, Tables 1 and 8. Weight quantization residuals by squared future-loss gradients, optimize head bits globally, buffer recent writes. Qwen3.5-4B nominal four-bit macro accuracy rises from STEP’s 31.44% to 69.83%, missing finals fall from 45.74% to 5.30%. Compare at matched runtime bytes against this and STEPQuant’s lifetime allocation.

Near-file checks, all opened including methods and supplementary material

arXiv:2611.38968 Joint KV-State Quantization: part — uniform feedback measures repetition and exhaustion.
arXiv:2510.08525 RLKV: part — rollout-trained head retention separates overlength and incorrect outcomes.
arXiv:2609.32663 Distance-KV: part — learns head-distance retention, not recurrent decay.
arXiv:2609.33051 SketchSSM: part — allocates head read ranks while preserving writes.
arXiv:2612.29580 Cannot Forget: part — causal slow-head protection at 16 bits.
arXiv:2512.07993 SkipKV: different — removes redundant sentences during generation.
arXiv:2606.02011 Extreme Low-Bit Inference: part — separates planning from commitment after weight quantization.
arXiv:2602.01203 Attention Sink: part — head statistics predict tolerance to value removal.
OpenReview:yjr2jX41qO ChanMix: part — protects retrieval-sensitive KV channels.
arXiv:2610.20641 AbridgeKV: part — compares accuracy and truncation under learned compression.
arXiv:2609.04098 Why Gated DeltaNet Survives: part — overwrite dissipates weight-induced errors.

Eight live searches. OpenReview blocked ChanMix, recovered through ICLR proceedings. Attention Sink PDF failed, HTML opened. No conclusion rests on listing-only evidence.
```