# Codex: GO
```text
VERDICT: GO — Whether retuning forgetting at each reduced width improves generated-answer quality over fixed-decay allocation at identical total runtime bytes remains open. Size unknown.

DECISION CHAIN
1. Observe accumulated rounding error and lost historical information on original-model generations.
2. Minimize whole-sequence forward KL over decay corrections separately for each recurrent head and candidate width.
3. Price each optimized pair by incremental KL per byte saved.
4. Rank these moves alongside KV-head reductions until the shared memory cap is met.

CLOSEST WORKS

DAMP (Aug 2026), p.6, Eq.15
https://arxiv.org/pdf/2608.27513
“The score favors key channels with large local quantization errors and weak subsequent decay.”
Uses decay to choose precision. Leaves decay unchanged.

Forget Faster, Think Shorter (Nov 2026), p.4
https://arxiv.org/pdf/2611.40077
“every decay rate by one factor, shared by all heads and set by hand”
Changes forgetting directly. Reports 11.7–18.6% shorter MATH-500 thinking. No width-conditioned optimization. Its discussion on pp.5–6 also identifies Mamba Modulation’s separately trained per-head retrieval factors.

Cannot Forget, Cannot Stop (Dec 2026), Table 1
https://arxiv.org/pdf/2612.29580
“Slowest 10% 77 +2.6 −3.0 88 [77, 99]”
Protecting slow heads in FP32 removes 88% of excess BF16 budget hits on Qwen3.5-9B. Establishes the need and a strong alternative intervention.

GGA+PW (Oct 2026), §4.2.3
https://arxiv.org/pdf/2610.39931
“Bit widths are allocated across the entire model”
Gradient-weighted recurrent allocation with recent-write protection. Table 1 reports 69.83 versus STEP+PW’s 63.67 on 4B. No decay search or KV competition.

Joint KV-Cache and Recurrent-State Quantization (Nov 2026), p.3
https://arxiv.org/pdf/2611.38968
“use uniform group quantization within each memory and leave the composition with intra-memory schemes to future work.”
Already studies the shared split. Error feedback costs an additional full-precision residual.

Additional implementation precedent (Oct 2026), allocation section
https://huggingface.co/blog/kotlarmilos/kv-cache-kl-budget
“The allocator chooses the feasible transition with the lowest estimated increase per byte saved”
Already implements the greedy KL rule for KV heads using ground-truth prefixes.

ON-FILE IDS
Full texts above. Remaining entries assessed from supplied listings only.

arXiv:2608.27513 | part | Decay-conditioned precision, fixed forgetting.
arXiv:2611.40077 | part | Direct decay intervention, shared multiplier.
arXiv:2612.29580 | part | Selective precision and causal forgetting intervention.
arXiv:2610.39931 | part | Global recurrent width allocation.
arXiv:2611.38968 | part | Joint memory split, uniform internal widths.
arXiv:2609.38169 | part | Propagated state-error sensitivity.
arXiv:2609.30950 | part | Readout-weighted state distortion.
arXiv:2610.15709 | part | Corrects lost writes through rounding and bypass.
arXiv:2610.15139 | part | Accumulated scale-state feedback.
NeurIPS2026-LCFM-173810 | part | Same scale-state mechanism.
NeurIPS2026:173810 | part | Same scale-state mechanism.
arXiv:2611.01864 | part | Temporal rounding-error correlation.
arXiv:2611.12127 | part | Generation degradation and stochastic rounding.
arXiv:2604.12374 | part | Stochastic recurrent rounding in deployment.
arXiv:2606.15007 | part | Hybrid inference precision practice.
arXiv:2609.39185 | part | Dither changes rounding noise.
arXiv:2609.04490 | part | Recurrent write-back damage.
arXiv:2610.29545 | part | State encoding and periodic correction.
arXiv:2610.39418 | part | Function-preserving recurrent reparameterization.
arXiv:2608.30386 | part | Decay-guided checkpoint compression.
arXiv:2612.12939 | part | Memory-horizon correction for pruning.
arXiv:2610.36617 | part | Recurrent rank allocation.
arXiv:2611.07552 | different | Projected state representation.
arXiv:2611.36893 | different | Checkpoint delta compression.
arXiv:2612.28739 | different | Online low-rank state representation.
arXiv:2612.02307 | different | Shared basis and residual.
arXiv:2612.07603 | different | Active versus inactive state storage.
github:Jeevash23/inside-deltanet-hybrids | part | Imposed memory half-life.
sglang#51531 | different | Runtime dtype issue.
arXiv:2611.34051 | different | Training stability.
arXiv:2608.18578 | different | Weight quantization and interference.
arXiv:2610.29378 | part | Generated-trajectory quantization recovery.
arXiv:2604.13440 | part | Forward-KL sensitivity.
arXiv:2611.23388 | part | Whole-model KL calibration.
arXiv:2610.06479 | part | Future-logit KL for KV eviction.
arXiv:2609.24298 | part | Joint bit-rank KV decisions.
arXiv:2605.08317 | part | Joint eviction and precision allocation.
arXiv:2605.06675 | part | Rate-distortion KV allocation.
arXiv:2610.18642 | part | Budgeted KV precision.
arXiv:2611.10096 | part | Shared byte controller across agents.
arXiv:2609.02029 | part | Head-level cache residency.
arXiv:2610.19605 | part | Mixed key precision.
arXiv:2612.22714 | part | Query-calibrated KV precision.
OpenReview:Ha1JYBbjAn | part | Per-head KV precision interactions.
OpenReview:yjr2jX41qO | part | Channel-level KV precision.
arXiv:2502.04420 | part | Layerwise KV precision search.
arXiv:2506.08018 | part | Gradient-guided KV allocation.
arXiv:2505.18610 | part | Progressive KV precision.
arXiv:2505.18610v2 | part | Progressive KV precision.
arXiv:2606.24033 | part | Position-aware KV bit allocation.
arXiv:2610.25431 | part | Decoder cache budget search.
arXiv:2609.07966 | part | Constrained KV selection.
arXiv:2610.05685 | part | Byte-matched precision-count tradeoff.
arXiv:2612.14202 | part | Runtime execution of mixed KV policies.
arXiv:2610.14754 | different | Recurrent signals guide KV eviction.
arXiv:2610.14754v2 | different | Recurrent signals guide KV eviction.
arXiv:2605.18475 | part | Global discrete precision budget.
arXiv:2611.35589 | part | Fisher-guided rate allocation.
arXiv:2410.14649 | part | Budget-preserving compression search.

NEED AND DECISIVE TEST

Hybrid-model serving operators already mitigate stalled forgetting through stochastic rounding or selective FP32. The measured BF16 failure establishes practical demand, but cannot establish the incremental gain at 2–8 bits.

Compare GGA+PW plus calibrated KV allocation against the identical shared allocator with frozen decay, globally tuned decay, and individually optimized decay. Include stochastic rounding. Charge scales, write windows, residuals and growing KV storage at matched peak bytes. Measure held-out sequence KL, retrieval, answer accuracy and budget hits. The first experiment should establish whether width-specific decay tuning beats these controls before investing in the full allocator.

All five selected PDFs opened. No selected full-text access failures.
```

# Claude: GO
```
VERDICT: GO — Nobody has measured how much extra KL or accuracy you get at 2–6-bit state from choosing a decay correction per (head, width) on top of width-only allocation at equal bytes. Size unknown, so this is the first measurement to take. Two hints exist, both from changing decay alone: +9.5 pts MATH-Dev at fp32 (2611.40077 §4.2) and +7.5 pts at bf16 from shortening only the slowest heads (2612.29580 §4.3).

Closest works (full text opened as arXiv HTML; the PDFs would not decode):
- Cannot Forget, Cannot Stop, arXiv 2612.29580 (2026-12). Abstract: "rounding to nearest, which stalls updates smaller than half a unit in the last place". §4.3 shortens the slowest heads' memory, which raises accuracy with fewer tokens. Shares the observation (rounding destroys forgetting) and the decay intervention. Differs at the decision step: the decay change is diagnostic only, bf16/fp16 only, and the fix it proposes is precision (fp32 heads, SR). No width × decay search, no KL fit, no KV queue.
- Forget Faster, Think Shorter, arXiv 2611.40077 (2026-11). §3: "A_h ← A_h + ln κ", with κ=2 picked "by hand". §2: "we keep the state in float32 and change the decay rate itself." Shares the correction knob (A_log). Differs: one global κ, no quantization, no objective.
- STEPQuant, arXiv 2609.38169 (2026-09). §3.2 minimises Σ_u L_u d_u(b_u) with lifetime weight L_u from the gate. Table 1: 6-bit 80.59 vs FP32 80.60. Shares per-head width chosen by decay. Differs: gate left fixed (Eq. 4), state only, no KV.
- GGA+PW, arXiv 2610.39931 (2026-10). §4.2: gradient-aware DP over {2,4,6,8}. App. B.5 leaves out "full-attention KV caches". Shares the per-head width DP. Differs: decay untouched, no joint KV.
- DAMP, arXiv 2608.27513 (2026-08). Eq. 15 risk score uses observed decay over H=256 steps. Only allocates precision. §6.3 has a fixed total budget for state plus KV, but only in a separate serving setup.

Ids from the files:
2612.29580 part (decay intervention only diagnostic) | 2611.40077 part (knob, no quantization) | 2608.27513 part (allocation, decay fixed) | 2609.30950 part (Gramian bits, gates kept full precision) | 2611.01864 part (decay bounds error; allocation only) | github inside-deltanet-hybrids part (imposed half-life, no quantization; not opened) | 2608.30386 DASC part (static decay horizon; listing only) | 2611.38968 part (joint KV+state, uniform widths) | 2611.12127 part (bf16 RTN; SR fix) | 2610.15709 different (rounding toward the write's sign) | 2610.15139 different (scale feedback) | 2609.39185 different (dither) | 2610.18139 different (weight error feedback) | 2609.04098 different (gates/weights, not state) | 2604.12374, 2606.15007 different (SR at fp16) | sglang#51531 different (measures the loss only) | 1901.06588 different (accumulator swamping, no decay) | 2612.28739 different (rank).

Other field: leaky LMS, where leakage is added to fight finite-precision drift at the cost of bias. It is the same trade written for a single filter. I saw it only in listings (Nascimento & Sayed 1999; Rocher 2010); Gitlin–Mazo–Taylor 1973 did not come up.

Is the need real: yes. STEPQuant, GGA and DAMP all compress state per head, and serving runs with a joint state/KV cap. Today people pick width per head with decay held fixed, use SR/dither at 16 bits, or apply a global κ edit.

Risk: the κ edit helps even at fp32. A gain could just be "forget faster" and not a correction for rounding.

Baseline the plan must beat: GGA DP widths (or STEPQuant) plus PW, with a separately tuned global κ (2611.40077) stacked on top, at equal packed bytes and with KV in the same queue. Report whether the joint (width, decay) gain beats the sum of the two applied separately.
```

Sources: [2612.29580](https://arxiv.org/html/2612.29580v1), [2611.40077](https://arxiv.org/html/2611.40077), [2609.38169](https://arxiv.org/html/2609.38169), [2610.39931](https://arxiv.org/html/2610.39931), [2608.27513](https://arxiv.org/html/2608.27513), [2609.30950](https://arxiv.org/html/2609.30950), [2610.39418](https://arxiv.org/html/2610.39418), [Nascimento–Sayed](https://infoscience.epfl.ch/record/233108?ln=en), [Rocher 2010](https://core.ac.uk/download/357572682.pdf)

