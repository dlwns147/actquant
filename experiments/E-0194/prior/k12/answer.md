# Codex: GO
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

# Claude: GO
```
VERDICT: GO — nobody has measured whether one write rule kept for the whole sequence (stochastic rounding, fp32 slow heads, or BDR) loses answer accuracy that a rule switched at </think> would recover, so the size is unknown; at bf16 the gap looks near zero (2612.29580 App. C: "accuracy among finished responses changes little"), and the first measurement is the 2–4-bit state at equal bytes.

Closest works
- arXiv:2612.29580 "Cannot Forget, Cannot Stop" (2026-12, full text). Shares step 1: rounding to nearest stalls decay, so heads cannot forget and the trace does not stop. "Keeping the slowest 10% in fp32 removes most of the degradation" (§4.3, Tab. 1, 88% [77,99]); "bf16 with stochastic rounding matches fp32" (abstract). Differs at the switch: "All runs decode one token per step, rounding the state at every token" (App. A). No phase arm, no retention test.
- arXiv:2611.12127 "Lost in Rounding" (2026-11, abstract only). Same-width SR brings Qwen3.5-9B back to 87.6% from 70.8%. Shares the thinking-phase rule. One rule for the whole sequence; does not split thinking from answer.
- arXiv:2610.15709 BDR+LRB (2026-10, abstract only). The "keep updates" rule: "rounds reversed elements toward their updates". One rule throughout; no recall or generation test seen.
- arXiv:2606.02011 (2026-06, full text). Phase-dependent precision: "let FP16 write a short plan and condition the 2-bit model on it" (§6, Tab. 2, +6.43 avg). Changes weights, not state write rules; no </think> trigger.
- arXiv:2510.01290 ThinKV (full text). KV bits set by thought type (R4E4T2, §5.1); "never assigns the answer a precision". KV, not state.

Ids from the files
2612.29580 part (step 1 shown; switch missing) | 2611.12127 part (step 1) | 2610.15709 part (answer rule, no switch) | 2611.40077 part (more forgetting shortens thinking; one checkpoint edit, not phase-gated; abstract) | 2611.37751 RTAQ part (aims at termination; weights/experts; listing only) | 2606.02011 part (phase precision; weights) | 2605.20315 Mix-Quant part (precision split by phase, prefill vs decode; weights) | 2611.01864 part (SR removes RTN cross terms; teacher-forced) | 2606.15007 / 2604.12374 Nemotron part (SR state at fp16; snippet) | 2611.38968 different (uniform widths) | 2610.15139 different | 2612.12635 different (forced terminator) | 2609.03633 different | 2606.00206 different | 2610.29545 PACE different | sglang#51531 different | 2605.22791 GDN-2 different (trained erase/write gates).

Is the need real?
Partly. Serving engines store the state in bf16 by default (sglang#51531; 2612.29580: up to −9.2 points under vLLM's default). Today people fix it with fp32 state, SR, or fp32 slow heads, all applied to the whole sequence. At 16 bits that leaves nothing for a switch to win. Below 8 bits the cost of SR in the answer phase (losing open obligations of the answer) is unmeasured anywhere I opened. 2612.29580 App. E shows the bf16 damage also reaches the answer phase (punctuation runs and repeated words), so answer-phase harm exists in at least one setting.

Baseline a plan must beat
Equal-byte single-rule arms on the same state codec: (a) SR for the whole sequence, (b) fp32/higher width for the slowest 10% of heads, (c) BDR for the whole sequence. Score answer accuracy, cap hits, and answer-phase recall. A switch is worth building only if it beats the best of (a)–(c).

Not opened in full
- ASTRO (ACL 2026.acl-long.1130): PDF did not parse; listing only (precision set by phase and by progress).
- RTAQ, Turnout 2611.27500: listing or search snippet only.
- 2610.15709, 2611.12127, 2611.40077: abstracts only.
```

Sources: [2612.29580](https://arxiv.org/html/2612.29580) · [2611.12127](https://arxiv.org/abs/2611.12127) · [2610.15709](https://arxiv.org/abs/2610.15709) · [2606.02011](https://arxiv.org/html/2606.02011) · [ThinKV 2510.01290](https://arxiv.org/html/2510.01290v1) · [2611.40077](https://arxiv.org/abs/2611.40077) · [ASTRO](https://aclanthology.org/2026.acl-long.1130/) · [RTAQ](https://arxiv.org/pdf/2611.37751) · [Turnout](https://arxiv.org/html/2611.27500)

