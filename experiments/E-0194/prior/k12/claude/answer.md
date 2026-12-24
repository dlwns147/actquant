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
