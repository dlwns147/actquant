# Codex: GO
```text
VERDICT: GO
Whether correcting systematic readout error before allocating the remaining distortion across both memories improves accuracy at equal live memory remains open. Size unknown. Measure that gain first.

What is already published

1. Joint KV-Cache and Recurrent-State Quantization (Nov 2026)
https://arxiv.org/pdf/2611.38968
§4.5: “We answer it by measuring L on a grid of (bkv,bs) pairs and reading off the Pareto frontier of memory against loss”
Already solves the shared-budget problem empirically. Uses uniform widths within each memory and write-back error feedback. No readout bias decomposition.

2. Low-Bit Recurrent States in Hybrid Language Models (Sep 2026)
https://arxiv.org/pdf/2609.30950
Proposition 1 assumes noise is “zero-mean, uncorrelated across rows and write-backs”
Derives accumulated readout distortion using an observability Gramian and allocates state bits accordingly. The proposed systematic component violates its starting assumption.

3. HeadQ (May 2026)
https://arxiv.org/html/2605.03562v1
§4: “compute score errors, subtract the attention-weighted constant mode, and measure the remaining weighted variance.”
Corrects visible key errors and allocates value precision. Removing softmax-invariant shifts differs from estimating systematic readout error across examples.

4. Who Should Share a Scale? (Dec 2026)
https://arxiv.org/pdf/2612.04275
Eq. 6: “This corrected output NMSE measures the combined contribution of all query heads after WO”
Optimizes post-correction attention distortion through token regrouping at fixed precision. Closest precedent for correction-aware optimization.

5. Low-Bit GDN Recurrent-State Quantization (Oct 2026)
https://arxiv.org/pdf/2610.39931
§4.1: “GGA determines head bit widths and FP16 pivots offline; PW maintains recent branches online”
Uses future-loss gradients and candidate residuals, with separate recent-write protection. State only.

Practical decision

Hybrid inference operators face a real tradeoff. Joint §6.6 reports Qwen3.5-4B GSM8K accuracy of 60% dense versus 55.5% with KV4/S6 feedback, statistically indistinguishable, but feedback adds 16 bits per state element. GGA+PW Table 3 costs 5.784 effective state bits at nominal four.

Compare against an empirical joint frontier combining GGA+PW and RateQuant or HeadQ, charging scales, queues, corrections and peak workspace. This combination is a proposed baseline. Test whether held-out corrected residual variance predicts better allocations than total readout MSE or gradient sensitivity during live decoding. Report paired accuracy, repetition and memory across context lengths.

ID audit
F = full text opened. L = listing or supplied notes only.
HeadQ and Jensen-bias PDFs failed to open. HTML versions opened.

2611.38968 | part | F joint budget and feedback, no readout decomposition
2610.11245 | part | L adaptive KV fetching, retained capacity unchanged
2612.23920 | different | L memory pathway interventions
2611.07552 | part | L state readout projection and rank allocation
2609.32942 | different | L retrieval handoff
2611.06084 | different | L propagation between memories
2609.25053 | different | L cross-model state transfer
2501.19392 | part | L adaptive KV precision
OpenReview:b47jrUdTcU | part | L state-guided KV eviction
2026.findings-emnlp.2061 | different | L memory-role interventions
2612.21548 | different | L memory-role reversal
2612.08134 | different | L memory localization
2606.15007 | part | L hybrid inference precision
2610.22130 | part | L attention-output perturbation for eviction
rStation:kv_cache_pareto_frontier/9 | part | L joint runtime accounting
2612.21564 | part | L residual codec bit allocation
2607.29591 | part | L attention contribution reconstruction
2609.24298 | part | L KV bit-rank optimization
2611.11319 | part | L verification-guided KV recovery
2611.01909 | different | L query formation
2605.07755 | part | L recurrent error dynamics
rStation:kv_cache_pareto_frontier/1 | part | L KV refinement selection
2508.04257 | part | L targeted KV error protection
2609.04434 | different | L memory-role interventions
2610.14754v2 | part | L state-guided KV eviction
NeurIPS2026-LCFM-173810 | part | L recurrent scale feedback correction
2612.04275 | part | F corrected attention-output optimization
2609.02029 | part | L KV residency with native recurrence
2609.07966 | part | L configuration selection under constraints
2609.33051 | part | L compressed state reads
pmlr:v267/chiang25a | part | L state quantization
PMLR:267/chiang25a | part | L duplicate Quamba2
PMLR:chiang25a | part | L duplicate Quamba2
2604.12374 | part | L recurrent rounding correction
2612.11620 | part | F learned eviction compensation
2610.36950 | part | L hybrid prompt KV coding
2609.04098 | different | L primarily weight and activation quantization
2505.18610v2 | part | L progressive KV precision
2505.18610 | part | L same progressive KV method
2612.28739 | part | L adaptive recurrent rank
2608.30386 | part | L decay-aware state compression
2610.18139 | part | L quantization error feedback
2610.15709 | part | L recurrent update preservation
2611.01864 | part | L temporal error correlation and rounding
2605.26266 | part | F Jensen correction from score variance
2610.29545 | part | L recurrent encoding correction
2611.12127 | part | L recurrent rounding damage
OpenReview:Ha1JYBbjAn | part | L KV allocation interactions
OpenReview:aqq2yGKhmU | part | L downstream operator sensitivity
2612.29580 | part | L recurrent rounding stalls
2502.04420 | part | L KV precision search
2610.15139 | part | L recurrent scale stabilization
2605.03562 | part | F visible KV error and correction
2609.30950 | part | F state readout variance allocation
2610.19605 | part | L key precision allocation
2609.38169 | part | F state lifetime and readout sensitivity
1807.08305 | part | L task-aware quantizer design
2612.22714 | part | L query-calibrated key allocation
2604.11501v2 | part | L attention-weighted value projection
2610.14754 | part | L duplicate GateSight
2610.25431 | part | L decoder cache allocation
2611.35589 | part | L Fisher-guided weight allocation
2608.04074 | part | L query-weighted key coding
2608.23599 | part | L KV rate-distortion allocation
2612.12939 | part | L recurrent pruning with lifetime correction
2605.18475 | part | L global precision optimization
NeurIPS2026:173810 | part | L duplicate scale-feedback study
2609.33923 | part | L quantization sensitivity estimation
2026.eacl-industry.9 | part | L KV and model compression frontier
2610.16020 | part | L inherited error compensation
2610.36617 | part | L state observability and rank allocation
2612.07603 | different | L inactive state storage
2606.03458 | part | L KV variance normalization
2610.02235 | part | L eviction retention and compensation
2605.17757 | part | L covariance-aware KV coding
2610.39931 | part | F state allocation and write protection
2605.08317 | part | L KV eviction and bit allocation
2606.24033 | part | L key rate-distortion allocation
2605.06675 | part | F KV reverse waterfilling
2610.18642 | part | L gradient-based KV allocation
2506.08018 | part | L gradient-based KV layer allocation
2512.19206 | part | L query-aware KV precision
2612.14202 | part | L KV policy runtime
2608.27513 | part | L decay-aware recurrent precision
2609.39185 | part | L recurrent dithering
2609.04490 | part | L recurrent write-back damage
```

# Claude: GO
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

