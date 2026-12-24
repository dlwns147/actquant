# Codex: GO
```text
VERDICT: GO — Whether ranking heads by causal stopping sensitivity and limiting extra decay to reasoning improves accuracy per GPU-hour over slow-head decay with unbiased rounding remains unmeasured; size unknown.

The proposed steps
1. Perturb each head’s retained state and measure the change in probability of </think>.
2. Rank heads by that causal effect.
3. Accelerate forgetting selectively until </think>.
4. Compensate weakened writes throughout generation.

Closest works, full texts opened

[Cannot Forget, Cannot Stop](https://arxiv.org/pdf/2612.29580), December 2026. The strongest overlap. Appendix E, Table 16 reads “fp32, slowest 10% shortened 30.2 −10.7 [−13.3, −8.2] 65.8 +7.5 [5.1, 9.8] 0.87”. Qwen3.5-9B gains 7.5 accuracy points using 13% fewer tokens. Table 11 measures the corresponding stopping-log-probability increase (+0.16 nats). Selection uses decay speed; stopping sensitivity is an outcome. Shortening is tested in FP32. Section 4.4 separately repairs quantized writes.

[Forget Faster, Think Shorter](https://arxiv.org/pdf/2611.40077), November 2026. Section 3, p.6: “one factor multiplies every rate in every head and layer”. Establishes decay-based reasoning control, without causal selection or phase switching.

[Lost in Rounding](https://arxiv.org/pdf/2611.12127), November 2026. Table 3: “Qwen3.5-9B 0.87 [0.58, 1.26] ×1.031 118 / 223 / 111 85.6 / 70.8 / 87.6”. Same-width stochastic rounding already recovers accuracy and termination without head selection.

[RTAQ](https://arxiv.org/pdf/2611.37751), November 2026. Equation 8: “an expert is termination-aware if it is activated on at least a fraction τ of the closing positions.” Protects MoE weights by activation frequency.

[Preserving Updates](https://arxiv.org/pdf/2610.15709), October 2026. Section 3.2: “we correct them by moving the rounded element Qt(s + d) one grid step in the direction of d”. Repairs write reversals and accumulates lost updates, without stopping control.

IDs — full text above; remaining classifications from local listings only

arXiv:2612.29580 | part | 1–4 separately, different selector
arXiv:2611.40077 | part | 3 global decay
arXiv:2611.12127 | part | 4 unbiased updates
arXiv:2611.37751 | part | 2 closing-position frequency
arXiv:2610.15709 | part | 4 directional rounding
github:Jeevash23/inside-deltanet-hybrids | part | 1 memory ablation
arXiv:2608.27513 | part | 2 decay-based precision
arXiv:2609.39185 | part | 4 dithering
arXiv:2611.01864 | part | 4 stochastic rounding
arXiv:2611.38968 | part | 4 error feedback
arXiv:2609.04490 | part | 4 feedback in temporal inference
arXiv:2610.39931 | part | 2,4 gradient allocation and write windows
arXiv:2609.38169 | part | 2 propagated error sensitivity
arXiv:2609.30950 | part | 2 Gramian weighting
arXiv:2612.12939 | part | 2 memory-adjusted Fisher ranking
arXiv:2612.28739 | different | 2 spectral rank allocation
arXiv:2608.30386 | different | 2 checkpoint compression
arXiv:2610.15139 | different | 4 scale instability
NeurIPS2026:173810 | different | 4 scale instability
NeurIPS2026-LCFM-173810 | different | 4 scale instability
arXiv:2607.05316 | different | 1 remaining-length prediction
arXiv:2510.08525 | part | 2 reasoning-head KV allocation
arXiv:2610.19934 | part | 3 termination steering
arXiv:2609.39801 | part | 3 token penalties
arXiv:2606.00206 | part | 3 hesitation suppression
arXiv:2612.12635 | part | 3 forced termination
arXiv:2612.11997 | part | 3 loop-triggered termination
arXiv:2606.02011 | part | 3 loop rescue
arXiv:2606.02011v2 | part | 3 loop rescue
arXiv:2609.03633 | part | 3 exit-token attention
sglang#51531 | part | 1 deployment failure measurement

Practical decision

Hybrid-model operators face real truncation losses. Existing 16-bit stochastic rounding already addresses the precision problem. Compare against it, exact-decay storage, and slowest-10% shortening combined with stochastic rounding, matching memory and token budgets. Ablate ranking, phase switching and write correction independently. Measure answer accuracy, truncation, GPU-seconds per correct answer and actual state bytes. The proposal specifies no explicit byte-allocation rule; establish that benefit separately.

All five selected PDFs opened.
```

# Claude: GO
```
VERDICT: GO
Nobody has tested extra decay on chosen heads together with write compensation on a low-bit state, and the loss it targets is measured. On Qwen3.5-4B GSM8K, the best published fix (error feedback) still leaves a 4-bit state at 0.345 vs bf16 0.600, with repetition 0.375 vs 0.086 (arXiv:2611.38968 §6.6). Whether decay closes that gap is unmeasured, so that is the first measurement.

Closest works (full HTML opened through a summarizer, except where marked)
- arXiv:2612.29580 (2026-12), "Cannot Forget, Cannot Stop". App. D: "the slowest 10% refers to the tenth of heads losing the largest fraction of updates to bf16". §4.3: decay alone ranks heads by update loss with ρ≥0.96. Table 16: "slowest 10% shortened: budget hits −10.7, accuracy +7.5, tokens 0.87" (Qwen3.5-9B) and +3.0 (27B). Shares: head ranking, extra decay on the top heads, stochastic rounding (SR) of lost updates. Differs: ranks by decay/update loss, not by d log p(</think>). Shortening ran on an fp32 state only. No state below 16 bit. Phase limit not stated.
- arXiv:2611.40077 (2026-11), "Forget Faster, Think Shorter". §3: "For every recurrent head in every recurrent layer we set…". A checkpoint edit with κ=2. Thinking 11.7–18.6% shorter on MATH-500, no accuracy loss. 2B MATH-Dev 66.5→76.0. Differs: all heads, whole generation, fp32 state. Its Limitations name subset edits as untested.
- arXiv:2611.38968 (2026-11), joint KV/state quantization. Eq. 11 error feedback: "the stored state freezes while the model keeps proposing changes". Shares: compensating writes lost to rounding. Differs: no decay edit, no per-head choice. Its residual buffer adds 16|S| bits per request (my estimate ≈25 MB on 4B), which a memory plan must charge.
- arXiv:2610.15709 (2026-10), BDR+LRB: lost small writes, rounded toward the update's direction, plus a low-rank buffer. Abstract only. No reasoning or termination test seen.

Is the need real? Yes. vLLM stores the state in bf16, and at 4–8 bit, runs hit the budget (99.5% hit at 6-bit RTN). Today people use fp32 for the slowest heads or SR (2612.29580), or error feedback (2611.38968). Caveat: this method edits dynamics. It does not allocate bytes. Its memory claim holds only if it lets a lower width match error feedback without the residual buffer.

Strongest baseline to beat: error feedback (or SR) at the same width, plus "slowest 10% by decay, shortened" (2612.29580 Table 16). Compare at equal bytes, buffer included. Two arms you must add: decay ranking vs your gradient ranking (ρ≥0.96 suggests they may coincide), and phase-limited vs whole-generation decay (2611.40077 saw no loss from whole-generation decay on math).

ids:
2612.29580 part – ranking + slow-head shortening published (fp32); low-bit + </think> scope open
2611.40077 part – extra decay published, all heads, fp32
2611.38968 part – write compensation published; no decay
2610.15709 part – write compensation (abstract only)
2611.12127 part – bf16 lengthens reasoning; SR fix; no decay arm
2609.38166 part – buffered writes (listing only)
2608.27513 part – allocation guided by decay (listing only)
2609.04490 part – error feedback on GRU state
github:tomalmog/carrykernel part – error feedback at INT8
2604.12374 part – SR fixes verbosity (listing)
2611.37751 part – termination-guided ranking, MoE weights
2610.15139 different – scale feedback
2611.01864 different – error accumulation
2610.39931 different – byte allocation
2609.38169 different – error propagation
2609.39185 different – dither
2610.19934, 2612.12635, 2612.11997, 2606.02011, 2609.03633 different – weight compression or forced stop
2607.05316, github:Jeevash23 different – not quantized state
```

Sources: [2612.29580](https://arxiv.org/html/2612.29580) · [2611.40077](https://arxiv.org/html/2611.40077) · [2611.38968](https://arxiv.org/html/2611.38968) · [2610.15709](https://arxiv.org/abs/2610.15709) · [LeapQuant](https://arxiv.org/html/2609.38166v1) · [STEPQuant](https://arxiv.org/pdf/2609.38169) · [termination circuit (LessWrong)](https://www.lesswrong.com/posts/ajhzc6ktEKyFeJFBS/the-termination-circuit-how-reasoning-models-stop-thinking)

