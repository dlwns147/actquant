```
VERDICT: GO — The loss is still there. Qwen3.5-4B GSM8K accuracy is .345 with a 4-bit state plus error feedback, versus .600 bf16 (arXiv:2611.38968 §6, as read through near.md and the repo summary). No paper splits what layers read into a systematic part and a residual part, so the size of what that split buys is unknown. Measuring it is the first experiment.

Closest works
- arXiv:2611.38968 (2026-11), full HTML opened. Shared: joint KV and state quantization on Qwen3.5 GDN hybrids, plus a noise-matched control. §4.5 says the frontier is read off a measured grid "rather than by solving (14) analytically." §7.1: "The interaction is therefore real but small, about 3% of the joint loss at small scale, and it vanishes at 9B." Differs at step 2: there is no bias/residual split, and its fix is error feedback (Eq. 11), which costs a 16|S|-bit buffer per request. Its near-additivity weakens the "joint" half of the plan.
- arXiv:2611.01864 (2026-11), HTML opened. Prop. 3 / Fig. 3(d): under RTN, "rounding errors from different steps can reinforce one another". The cross term is "predominantly positive under RTN" and near zero under SR. Differs: it measures ‖E_t‖_F of the state, not the readout. It allocates by decay, and the KV cache is unspecified.
- arXiv:2609.38169 STEPQuant (2026-09), HTML opened. Eq. 8 minimises Σ L_u d_u(b_u) under a bit budget. Differs: it has no bias/variance split, and it allocates over the state only.
- arXiv:2605.26266 (2026-05), seen only through the search summary. It corrects the systematic attention-mass shift (Jensen) from zero-mean key noise. Differs: it is built for video diffusion, its LLM test is prefill only, and it has no recurrent state.
- arXiv:2604.12374 Nemotron 3 Super: the PDF would not open. The snippet says RTN bias in the SSM cache raises verbosity and SR fixes it. That is bias versus noise at 16 bits, with no allocation.

Ids from the files
2611.38968 part (step 2: no systematic/residual split) | 2611.01864 part (split at state level, not at readout or KV) | 2609.38169 part (state-only allocation) | 2609.30950 part (Gramian state allocation, abstract only) | 2610.39931 GGA+PW part (state-only, gradient × residual) | 2605.26266 part (KV bias correction only) | 2604.12374 / 2606.15007 Nemotron part (bias versus SR at 16 bits) | 2612.29580 part (bf16 stall, per-head fp32) | 2611.12127 different (16-bit lengths) | 2610.15139 / NeurIPS2026-LCFM-173810 part (scale feedback, per-layer) | 2610.15709 BDR+LRB part (write-sign rounding, no read statistic) | 2610.29545 PACE different (rounding schedule) | 2609.24298 KV-COBRA different (KV-only allocation) | 2611.07552 SPARE / 2612.28739 FastRebase different (rank, not precision) | 2610.18139 part (error feedback for weights, snippet only)

Is the need real
Yes. 2611.38968 says a serving engine "must divide one budget" between the two memories. Practice today is a uniform grid sweep: KV4/S6 plus error feedback at 32% of the bf16 cache, +0.04 nats on 4B. Alternatively, state-only allocators such as STEPQuant, GGA+PW or the Gramian method are used with the KV cache at a fixed width.

Strongest comparator
The 2611.38968 grid frontier with error feedback, with its residual buffer charged to memory. Pair it with a state-only allocator (GGA+PW or STEPQuant) at matched packed peak. The joint allocation must beat independent allocation, which the 3%/0% interaction suggests will be hard. The codec correction must beat both error feedback and SR at equal bytes.
```

Sources: [2611.38968](https://arxiv.org/html/2611.38968), [2611.01864](https://arxiv.org/html/2611.01864), [STEPQuant](https://arxiv.org/html/2609.38169), [2609.30950](https://arxiv.org/abs/2609.30950), [2610.39931](https://arxiv.org/abs/2610.39931), [2605.26266](https://arxiv.org/html/2605.26266v1), [Nemotron 3 Super](https://arxiv.org/pdf/2604.12374), [hybridquant repo](https://github.com/skytinstone/hybridquant)
