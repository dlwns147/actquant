# Codex: GO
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

# Claude: STOP
```
VERDICT: STOP
The core of this method is already published. LinQuant (2610.39418) and LoReS (2611.01864) both rotate the queries and keys with a random-sign Hadamard, which is exact under scalar decay, and quantize the state in the rotated basis. LoReS also measures when that rotation helps (Mamba-2) and when it hurts (Qwen3.5 GDN at low bits). What is left is your Nemotron number, KL x .435/.349/.576 against the same unrotated GGA+PW codec, plus a Qwen3.5 check. That is a tuning result for one codec. It does not change what a practitioner does: try key-side rotation per model, which the papers already advise.

Closest works
- LinQuant, arxiv.org/html/2610.39418, 2026-10. §3.2, invariance 1/7 (key-side rotation R_QK): "we use random signed Hadamard rotations"; "Invariance thus holds with no decay or scalar decay"; it "preserves query/key inner products". Under diagonal decay "the recurrent state cannot be carried in a globally rotated basis". Shared steps: rotate q,k instead of S, exactness argument, random signs ("Random Hadamard signs improve most of the query–key rotation comparisons"). Differs: prefill kernels only, INT8/INT4 with an FP32 carry; Table 2a (Qwen3.5-4B PPL 8.056 FP / 8.114 / 8.066) uses value-axis invariances 3–4, not key rotation. No decode storage, no 2–3 bit (App. G.3 would not open), and the k k^T covariance is not argued.
- LoReS, arxiv.org/html/2611.01864, 2026-11. Persistent decode state, "dequantized, updated, and requantized after every decode step". §4.4: "random Hadamard rotations reduce one-step quantization error", but with value-axis grouping R_k "can increase it… particularly at low bit widths". "Rotation… leaking quantization error into usually suppressed query dimensions", most visible for Qwen-3.5 at INT4 (Fig. 5). Most Mamba-2 heads benefit (search snippet). Shared: the same intervention on GDN and Mamba-2 hybrids at 4–8 bit. Differs: integer grids with SR, not GGA row×column scales with nearest rounding and PW; no 2–3 bit hybrid result. Fig. 5 and App. E.2 (Table 16) did not open.
- 2610.15709 (BDR+LRB), listing and search snippet only: "a Hadamard rotation suppresses outliers… but the perplexity at long contexts remains far above… FP32".

Ids
- 2610.39418 LinQuant: same (rotation and exactness steps)
- 2611.01864 LoReS: same (decode-time storage; when it helps or hurts)
- 2610.15709 BDR: part (Hadamard used as a baseline)
- PMLR:267/chiang25a and pmlr:v267/chiang25a Quamba2: part (Hadamard on the out-proj input, not on the state)
- 2501.13484 MambaQuant: part (rotation of weights and activations)
- 2609.23125: part (Hadamard on activations)
- Q-Mamba (findings-acl.551, both ids): different (state/channel scales, no rotation)
- 2610.39931 GGA+PW: different (the codec this builds on)
- 2611.38968: different (uniform widths)
- 2611.07552 SPARE, 2610.36617 BASS, 2612.28739 FastRebase, 2609.33051 SketchSSM, 2612.02307: different (low-rank bases, not same-byte rotation)
- 2609.39185, 2610.29545 PACE: different (rounding schedule)

Is the need real?
Yes. Anyone storing a low-bit hybrid state, Qwen3.5 or Nemotron-H, meets it. Today they use INT8/FP8 with SR (LoReS) or GGA+PW, and they try LinQuant/LoReS key rotation per model.

Strongest practice to compare with
LoReS (SR, value-axis grouping, with and without R_k), and LinQuant R_QK on top of GGA+PW.

Settings
- State scale grouping: LoReS shows that rotation's sign flips with grouping (value-axis: hurts; key-axis: R_v helps). Row×column GGA is untested there, so it could go either way.
- Rounding: LoReS uses SR ("limits error reinforcement"); the benefit "need not persist under repeated requantization". Yours is nearest.
- Random signs: LinQuant finds random beat deterministic, so the user's choice matches the papers.
- PW, widths, KV code, cap, items, sampling, metric: inherited; no published work sets them otherwise for this question.
```

Sources:
- [LinQuant (2610.39418)](https://arxiv.org/html/2610.39418)
- [Quantizing Recurrent LMs Is Easier Than You Think (2611.01864)](https://arxiv.org/html/2611.01864)
- [Preserving Updates in Low-Bit Recurrent State Quantization (2610.15709)](https://arxiv.org/html/2610.15709)
- [Low-Bit GDN Recurrent-State Quantization, GGA+PW (2610.39931)](https://arxiv.org/pdf/2610.39931)
- [Joint KV-Cache and Recurrent-State Quantization (2611.38968)](https://arxiv.org/pdf/2611.38968)

