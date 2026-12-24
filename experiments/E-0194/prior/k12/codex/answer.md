```text
VERDICT: GO — Whether switching recurrent write rules at </think> preserves more outstanding answer requirements than the best static allocation at identical bytes and stopping rates remains unmeasured. Size unknown.

The proposed steps
1. Measure old-content loss per head under candidate write rules and estimate gradient-weighted damage.
2. During thinking, favor effective forgetting to encourage termination.
3. At the generated </think>, switch to minimum old-content loss under the same memory and damage constraints.
4. Test whether subsequent generation fulfills more outstanding requirements.

Closest work, full texts opened

[Cannot Forget, Cannot Stop](https://arxiv.org/pdf/2612.29580), Dec 2026, p.19: “the stalls-only arm itself matches fp32 on both models.” Selective stochastic rounding restores lost updates and termination. No answer-specific reversal.

[Forget Faster, Think Shorter](https://arxiv.org/pdf/2611.40077), Nov 2026, §4.3: “The edit shortened thinking for all three models, by 11.7%, 17.2% and 18.6%”. Doubles decay globally. Appendix B measures answer length and correctness, without switching.

[Low-Bit GDN](https://arxiv.org/pdf/2610.39931), Oct 2026, §5: “each combination uses the frozen precision configuration at its corresponding nominal budget.” Gradient-aware allocation plus an eight-write window reaches 69.83 macro accuracy versus 75.54 FP32 on 4B, at 5.784 effective bits/value (Table 1, Appendix B.5).

[DAMP](https://arxiv.org/pdf/2608.27513), Aug 2026, p.10: “then realizes the allocation as a static mixed-precision layout.” Measures persistence of quantization error, distinct from preservation of useful old content.

[Lost in Rounding](https://arxiv.org/pdf/2611.12127), Nov 2026, Table 3: “bf16 SR on all heads, same storage as bf16 RTN.” Qwen3.5-9B cap hits fall from 223 to 111 of 590. No boundary switch.

[ vLLM #39416](https://github.com/vllm-project/vllm/issues/39416), Apr 2026, implementation proposal: “allow different bit widths for the think-phase and answer-phase tokens based on measured redundancy.” Explicit marker switching already proposed for KV. Measures attention distortion.

File IDs — * listing only

arXiv:2612.29580 | part | restores forgetting
arXiv:2611.40077 | part | accelerates forgetting globally
arXiv:2610.39931 | part | frozen gradient allocation
arXiv:2608.27513 | part | static decay-aware allocation
arXiv:2611.12127 | part | head-selective rounding
arXiv:2610.15709* | part | write correction
arXiv:2609.38169* | part | headwise propagated error
arXiv:2609.30950* | part | readout-weighted allocation
arXiv:2611.38968* | part | feedback correction
arXiv:2609.39185* | part | dithered writes
arXiv:2611.01864* | part | correlated rounding errors
arXiv:2610.15139* | part | scale feedback
NeurIPS2026-LCFM-173810* | part | scale feedback
NeurIPS2026:173810* | part | scale feedback
arXiv:2610.29545* | part | periodic write correction
github:tomalmog/carrykernel* | part | feedback residual
arXiv:2609.04490* | part | temporal write correction
arXiv:2612.12939* | part | memory-length-adjusted Fisher
arXiv:2608.30386* | different | checkpoint horizons
arXiv:2612.28739* | different | rank allocation
arXiv:2611.07552* | different | fixed projection
arXiv:2610.39418* | different | invariant rotation
arXiv:2612.01267* | part | equal-storage state codecs
arXiv:2605.22791v2* | part | separates erase and write
arXiv:2605.22791* | part | separates erase and write
arXiv:2611.37751* | part | termination-sensitive expert bits
arXiv:2510.01290* | part | thought-adaptive KV
arXiv:2505.18610* | part | progressive KV precision
arXiv:2505.18610v2* | part | progressive KV precision
arXiv:2611.14418* | different | uncertainty-triggered weight bits
arXiv:2612.12635* | different | forced termination
arXiv:2612.11997* | different | loop-triggered answering
arXiv:2612.12491* | different | early answer probes
arXiv:2609.03633* | part | boundary validity
arXiv:2611.21946* | part | commitment loss before stopping
arXiv:2609.04434* | part | recurrent behavioral control
2026.findings-emnlp.2061* | part | recurrent behavioral control
arXiv:2612.23920* | part | transfer to KV
arXiv:2612.20573* | different | isolated recall
sglang#51531* | part | serving termination failure

Need and comparison

Hybrid-model serving teams demonstrably lose completion accuracy under reduced state precision. Existing stochastic rounding already addresses much of that need. The remaining answer-preservation benefit is hypothetical. The 5.71-point GGA gap cannot be attributed to forgetting.

Compare against GGA+PW at actual equal bytes, tuned constant decay, and each proposed rule held throughout. Branch identical completed thinking prefixes into alternative answer rules. Measure outstanding constraint fulfillment, correctness, and switching overhead, then verify end-to-end cap rates. A switch cannot recover content already erased.

All five selected PDFs and the implementation proposal opened.
```