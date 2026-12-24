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