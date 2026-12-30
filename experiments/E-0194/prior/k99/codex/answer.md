```text
VERDICT: GO — Whether key-axis rotation improves completed-answer accuracy at equal runtime memory under 2–4-bit delayed write-back remains open, size unknown. The rotation itself is published.

What happens

1. Fix a random signed Hadamard basis before decoding.
2. Rotate queries and keys, or C and B, so reads, writes, decay and key-directed erasure preserve the full-precision computation.
3. Quantize the transformed state with two-axis scales and nearest rounding, encoding once per nine writes with eight FP8 slots.
4. Compare against identical unrotated storage. question.md reports Nemotron KL reductions of 56.5%, 65.1% and 42.4% at 4, 3 and 2 bits. Qwen and completed-answer gains remain unmeasured.

Closest published work

Tumma et al., LinQuant, October 2026
https://arxiv.org/pdf/2610.39418
Page 5, key-side rotation: “In this work, we use random signed Hadamard rotations.” Establishes steps 1–2, including the implicit state transformation. Evaluates low-precision prefill.

Nazari et al., LoReS, November 2026
https://arxiv.org/pdf/2611.01864
§4.4: “Rk can increase it with value-axis grouping”
Appendix E, Table 15, INT4 stochastic rounding: key rotation changes excess cross-entropy from 0.5198 to 0.1926 on Nemotron-H but 2.6319 to 5.4741 on Qwen-3.5. Table 16 shows smaller one-step errors on both. This directly challenges generalization of the proposed benefit.

Li et al., Preserving Updates, October 2026
https://arxiv.org/pdf/2610.15709
Table 2: “INT4+Had applies a Hadamard rotation before INT4 quantization.” GDN WikiText-103 8K perplexity improves from 79.76 to 53.71 at identical 4.50 bits. Every-step encoding. Axis unspecified.

Huang et al., GGA+PW, October 2026
https://arxiv.org/pdf/2610.39931
Appendix B, algorithm line 19: “Encode and write back old at every step”
Eight FP8 slots therefore do not establish the proposed nine-write schedule.

Shang et al., BASS, October 2026
https://arxiv.org/pdf/2610.36617
Equation 5: “At r = N with Q orthonormal, the transform is exact”
Same B/C transformation, followed by rank reduction.

File IDs

arXiv:2610.39418 | part | Exact signed key rotation, prefill.
arXiv:2611.01864 | part | Same recurrent rotation experiment, different quantizer and schedule.
arXiv:2610.15709 | part | Equal-byte Hadamard state baseline.
arXiv:2610.39931 | part | Two-axis quantization and FP8 queue, every-step encoding.
arXiv:2610.36617 | part | Exact Mamba-2 coupling rotation, rank reduction.

Remaining IDs assessed from local listings only

arXiv:2611.07552 | part | Fixed orthogonal key projection, reduced rank.
arXiv:2609.33051 | part | Fixed read basis, full writes.
arXiv:2612.28739 | different | Adaptive low-rank value basis.
arXiv:2612.02307 | different | Shared value basis and residual.
arXiv:2602.04852 | different | Selects existing query/key channels.
arXiv:2501.13484 | part | Rotation for Mamba quantization.
doi:10.18653/v1/2025.findings-acl.551 | part | Two-axis state scales.
ACL:2025.findings-acl.551 | part | Same Q-Mamba paper.
PMLR:267/chiang25a | different | Output Hadamard and state permutations.
pmlr:v267/chiang25a | different | Same Quamba2 paper.
PMLR:chiang25a | different | Same Quamba2 paper.
arXiv:2609.38169 | part | Delta-rule state quantization and propagated error.
arXiv:2610.15139 | part | Repeated quantization and scale feedback.
NeurIPS2026:173810 | part | Same scale-feedback work.
NeurIPS2026-LCFM-173810 | part | Same scale-feedback work.
arXiv:2608.27513 | different | Decay determines precision.
arXiv:2611.38968 | part | Joint storage objective, error feedback.
github:tomalmog/carrykernel | different | Persistent correction residual.
arXiv:2609.04490 | part | Recurrent write-back damage.
arXiv:2609.04098 | different | Quantizes projections.
arXiv:2608.25188 | part | Transform coding under shared scales.
arXiv:2608.02691 | part | Output-aware rotation of ordinary KV.
arXiv:2605.17757 | part | Calibrated rotation of ordinary KV.
arXiv:2609.24298 | part | Rotated KV bit/rank allocation.
arXiv:2609.38121 | part | Adaptive KV transform coding.
arXiv:2608.14191 | part | KV transform coding.
Choi:WarpQuant | different | Weight rotation and sensitivity.
release:WarpQuant | different | Same WarpQuant release.

Need and strongest comparison

Hybrid inference engineers already use LoReS in vLLM. GGA@4+PW-S8 reaches 69.83% versus 75.54% FP32 on Qwen3.5-4B at 5.784 effective state bits (Tables 1 and 3). That 5.71-point deficit establishes a real need.

Compare published GGA+PW, LoReS-style stochastic rounding and both rotation axes. Cross rotation with every-step versus nine-write encoding at matched peak bytes. Measure natural-end accuracy first on Qwen, where published rotation results reverse.

All five closest PDFs opened. The defensible contribution is identifying and exploiting when delayed low-bit storage changes rotation’s benefit.
```