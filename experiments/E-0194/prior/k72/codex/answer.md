```text
VERDICT: GO — Whether choosing between recurrent-state and KV demotions by remaining-horizon damage per byte improves naturally completed correct answers at equal peak memory remains unmeasured, size unknown.

DECISION SEQUENCE
1. Calibrate label-free output KL from jointly lowered units.
2. Measure width-specific closed-loop state-error accumulation.
3. At memory pressure, estimate remaining generation capacity.
4. Price state by remaining accumulation and KV by remaining tokens.
5. Demote the cheapest head/component per reclaimed byte and repeat.

CLOSEST FULL TEXTS

Shin, November 2026, https://arxiv.org/pdf/2611.38968
§2, p.3 “We therefore use uniform group quantization within each memory and leave the composition with intra-memory schemes to future work.”
Already solves the shared-budget split. No online competition between individual heads.

Huang et al., October 2026, https://arxiv.org/pdf/2610.39931
§4, p.7 “deployment directly uses the frozen pivot set and bit-width table, without backpropagation.”
Future-loss sensitivity, global head allocation and PW are established. Allocation stays fixed during decoding.

DAMP, August 2026, https://arxiv.org/pdf/2608.27513
Conclusion, p.10 “It ranks key channels using quantization error and decay-based error retention estimated during calibration”
Captures recurrent persistence through offline decay estimates. No remaining-capacity repricing.

PM-KVQ, May 2025, https://arxiv.org/pdf/2505.18610
§3, p.4 “Once the memory budget is fully utilized, we apply a bit-width shrinking strategy”
Already implements progressive pressure-triggered demotion within KV.

MultiAlloc, October 2026, https://arxiv.org/pdf/2610.18642
Appendix, p.15 “The objective selects one precision candidate for each layer while satisfying the given memory constraint.”
KV-only allocation. Table 1 beats PM-KVQ 46.35 versus 44.95 at 423 MB.

NEED AND COMPARATOR

Hybrid inference operators genuinely face premature exhaustion. Shin §6.6 reports 99.5% versus 48.5% hitting 4,096 tokens with six-bit state versus BF16. This establishes the need, not the proposed gain.

Compare against a validation-optimized shared split combining GGA+PW and MultiAlloc or progressive PM-KVQ. Also remove horizon weighting alone. Measure paired natural-completion accuracy on fresh items at matched packed peak, including conversion workspace.

SETTINGS

Weights and items — GGA §5 uses frozen benchmark lists. AWQ and completion-selected sampling effects unknown.
Sampling — inherited engine settings unverified. GGA matches 1/.95/20.
Cap and metric — GGA allows 100K tokens and repetition stopping. Shin uses 4K. Cross-protocol effect unknown.
Exact window and KV codec — PM-KVQ protects first token and uses 16/8/4/2. Table 4 equivalent versus direct shrinking gains 26.25 AIME points.
State and G — GGA §5.1 retains 32 FP16 heads, excludes 3-bit. Table 7 PW-S8@4 beats GGA@5 by 2.60 points at similar storage.
Inherited correction clip .5 and lambda .05 — unverified.
Forgetting — https://arxiv.org/pdf/2611.40077 p.3 κ=2 shortens thinking 11.7–18.6%.
S — Shin §6.6 feedback raises KV4/S6 accuracy .100→.555, costing 16 extra state bits (§5).

LOCAL IDS
Full texts above. Remaining classifications use supplied listings only. No attempted PDF failed.

arXiv:2611.38968 | part | shared split, uniform widths
arXiv:2610.39931 | part | frozen state-head allocation
arXiv:2608.27513 | part | decay-based persistence
arXiv:2505.18610 | part | pressure-triggered KV shrinking
arXiv:2505.18610v2 | part | same progressive KV method
arXiv:2610.18642 | part | budgeted KV optimization
arXiv:2609.38169 | part | propagated state-error sensitivity
arXiv:2609.30950 | part | recurrent readout Gramian
arXiv:2610.15139 | part | closed-loop scale feedback
NeurIPS2026:173810 | part | scale-state feedback
NeurIPS2026-LCFM-173810 | part | scale-state feedback
arXiv:2610.15709 | part | recurrent update preservation
arXiv:2611.07552 | part | state-head rank allocation
arXiv:2608.30386 | part | static decay horizon
arXiv:2612.12939 | part | finite-window sensitivity correction
arXiv:2610.36617 | part | state rank allocation
arXiv:2611.40077 | different | changes forgetting directly
arXiv:2611.12127 | different | diagnoses reasoning inflation
arXiv:2612.29580 | different | recurrence rounding diagnosis
arXiv:2604.12374 | different | stochastic rounding intervention
arXiv:2612.28739 | different | low-rank state codec
arXiv:2612.07603 | different | active versus resting state storage
arXiv:2603.08727 | part | online KV demotion and eviction
arXiv:2611.29497 | part | competing compression utilities
arXiv:2608.23599 | part | online page demotion
arXiv:2612.18060 | part | physical precision reclamation
arXiv:2605.08317 | part | distortion-priced KV bits
arXiv:2605.06675 | part | separable rate-distortion allocation
arXiv:2606.24033 | part | channel bit allocation
arXiv:2609.24298 | part | joint KV bit/rank choice
arXiv:2502.04420 | part | layer K/V sensitivity
arXiv:2506.08018 | part | gradient-priced KV layers
arXiv:2611.10096 | part | coordinated KV widths
arXiv:2612.22714 | part | query-priced KV precision
arXiv:2610.19605 | part | mixed key precision
arXiv:2512.19206 | part | query-aware KV widths
arXiv:2608.28911 | part | semantic KV precision
arXiv:2501.19392 | part | adaptive KV quantization
arXiv:2612.21564 | part | coupled KL allocation
OpenReview:Ha1JYBbjAn | part | K/V head interactions
arXiv:2610.06479 | part | future-output KL pricing
arXiv:2604.13440 | part | KL sensitivity calibration
arXiv:2609.02029 | part | hybrid head residency
arXiv:2610.25431 | part | layer budget search
arXiv:2509.08315 | part | evolutionary cache allocation
arXiv:2510.08525 | part | learned reasoning-head budgets
arXiv:2510.01290 | part | reasoning-stage compression
arXiv:2609.07966 | part | constrained per-request choice
arXiv:2607.16892 | part | uncertain output-length reservation
arXiv:2611.35589 | part | marginal Fisher distortion
arXiv:2605.18475 | part | global mixed-bit allocation
arXiv:2608.30564 | part | coupled module pricing
arXiv:2609.33923 | part | label-free precision sensitivity
OpenReview:b6qQmQ2F13 | part | memory versus reasoning length
arXiv:2512.01953 | part | model/KV frontier
2026.eacl-industry.9 | part | model/KV frontier
doi:10.18653/v1/2026.eacl-industry.9 | part | model/KV frontier
ACL:2026.eacl-industry.9 | part | model/KV frontier
arXiv:2612.14202 | different | execution backend
arXiv:2402.02750 | different | KV codec
arXiv:2610.14754 | different | state-guided KV selection
arXiv:2610.14754v2 | different | state-guided KV selection
arXiv:2609.27470 | different | state-guided eviction
OpenReview:b47jrUdTcU | different | recurrent-guided retention
rStation:kv_cache_pareto_frontier/9 | different | decode cost crossover
rStation:kv_cache_pareto_frontier/1 | part | heterogeneous KV page widths
rStation:kv_cache_pareto_frontier/8 | different | measured baseline frontier
```