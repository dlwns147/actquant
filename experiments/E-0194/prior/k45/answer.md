# Codex: GO
```text
VERDICT: GO
Whether jointly scheduling recurrent-head and KV-block demotions improves generated-answer accuracy over separately optimized policies at the same hard memory cap remains unmeasured; size unknown.

Steps
1. Replay a precision reduction at each candidate time, holding each head’s forgetting dynamics identical across widths.
2. Measure subsequent output damage and weight it by generation survival probability.
3. Jointly select irreversible lowering times by integer programming, enforcing resident bytes at every token.

Closest full texts

Shin, November 2026
https://arxiv.org/pdf/2611.38968
§2: “We therefore use uniform group quantization within each memory and leave the composition with intra-memory schemes to future work.”
Already solves the hybrid budget split. §4.4 extrapolates longer-context memory while holding 512-token loss constant. No within-generation schedule.

Liu et al., July 2026 revision
https://arxiv.org/pdf/2505.18610
§3.4: “solve the Integer Programming problem to set the proper Fbit for each transformer block”
Already combines integer allocation and progressive KV demotion. §3.1 triggers shrinking when memory fills. The optimizer selects final widths, leaving timing implicit.

Yao et al., November 2026 revision
https://arxiv.org/pdf/2609.38169
Appendix A: “Here Wt,H is the readout-error Gram matrix”
Already derives cumulative future readout damage from a state perturbation. Implementation, p.6: “fixing the packed layout across requests.” No survival-weighted timing search.

Dentamaro et al., August 2026
https://arxiv.org/pdf/2608.23599
§3.2: “Once a block exits the recent window (regulated via a retire after parameter), its assigned precision becomes immutable.”
Already allocates irreversible KV-page precision using causal attention and distortion. Retirement time is prescribed.

He and Yu, December 2026
https://arxiv.org/pdf/2612.27765
§VIII: “offline sweeps across all tested configurations yield identical discrete head allocations for all positive horizons”
Already combines continuation-aware KV risk with integer-byte knapsack allocation. This is particularly strong counterevidence to assuming horizon weighting changes decisions. Allocation precedes decoding.

Need and first measurement

Hybrid serving engineers face a real tradeoff. Shin §6.3 reports Qwen3.5-4B KV4/S6 with feedback at 13.6 MB, +0.044 nats, GSM8K 55.5% versus 60.0% BF16 (p=.31). That gap does not establish recoverable scheduling gains.

Compare against an optimized hybrid split combining STEPQuant or GGA+PW with PM-KVQ and causal page demotion. Measure paired free-running accuracy at identical packed peak bytes, charging residuals, scales and transition workspace. Ablate survival weighting and joint timing separately. Check whether lowering precision itself changes termination probabilities.

Local candidate IDs
Unless marked full, classifications use supplied listings only. No attempted closest full text failed to open.

arXiv:2611.38968 | part | shared static split, step 3, full
arXiv:2505.18610v2 | part | final-width integer search, step 3, full
arXiv:2505.18610 | part | same work, progressive KV shrinking, full revised text
arXiv:2609.38169 | part | future readout Gramian, steps 1–2, full
arXiv:2608.23599 | part | monotone KV retirement, step 3, full
arXiv:2612.18060 | part | pressure-triggered request demotion, step 3, full
arXiv:2608.27513 | part | offline decay-based state precision, steps 1–2, methods opened
arXiv:2610.18642 | part | layer/token budget allocation, step 3, methods opened
arXiv:2609.30950 | part | Gramian-weighted state distortion, step 2
arXiv:2610.39931 | part | writeback adjoint and head widths, steps 1–2
arXiv:2612.29580 | part | precision-dependent forgetting and termination, steps 1–2
arXiv:2609.38166 | part | periodic state requantization, step 3
arXiv:2610.29545 | part | fixed buffered rounding interval, step 3
arXiv:2610.15709 | different | repairs writes without future scoring
arXiv:2611.07552 | part | static per-head state ranks, step 3
arXiv:2612.28739 | part | decay-aware fixed rank profile, step 3
arXiv:2608.30386 | part | decay-based checkpoint compression, step 2
arXiv:2612.07603 | part | running/resting precision switches, step 3
arXiv:2612.12939 | part | finite-window lifetime correction, step 2
arXiv:2610.36617 | part | state spectral rank allocation, step 3
arXiv:2603.08727 | part | online KV demotion under cap, step 3
arXiv:2611.29497 | part | capacity-triggered KV utility comparison, step 3
arXiv:2510.01290 | part | thought-dependent compression and output length, steps 2–3
arXiv:2607.16892 | part | output-length uncertainty for reservations, step 2
arXiv:2603.10335 | part | predicted reasoning length, step 2
arXiv:2610.06479 | part | future-logit KL eviction score, step 2
arXiv:2610.07643 | part | sampled continuation importance, step 2
arXiv:2608.07855 | part | paired page deletion across commits, steps 1–2
arXiv:2612.01782 | part | future-use distillation, step 2
arXiv:2510.00636 | part | expected future attention, step 2
ACL:2025.emnlp-main.1732 | part | lookahead eviction scores, step 2
arXiv:2610.22130 | part | output perturbation for eviction, step 2
arXiv:2607.28495 | part | fixed-prefix cache intervention, step 1
arXiv:2612.08134 | part | hybrid memory ablation, step 1
arXiv:2605.08317 | part | joint eviction and bit allocation, step 3
arXiv:2605.06675 | part | separable KV rate-distortion allocation, step 3
arXiv:2502.04420 | part | static layer sensitivity search, step 3
arXiv:2506.08018 | part | gradient-based KV widths, step 3
arXiv:2611.10096 | part | coordinated KV precision, step 3
arXiv:2606.24033 | part | position-aware KV bits, step 3
arXiv:2612.22714 | part | query-weighted historical distortion, step 2
arXiv:2609.24298 | part | joint KV rank and bit selection, step 3
arXiv:2609.32663 | part | frozen distance-dependent retention, step 3
arXiv:2609.02029 | part | hybrid per-head KV windows, step 3
arXiv:2610.25431 | part | task-guided inference-cache search, step 3
arXiv:2509.08315 | part | evolutionary retention search, step 3
arXiv:2609.07966 | part | prompt-level peak-constrained selection, step 3
arXiv:2512.01953 | part | static systems memory frontier, step 3
arXiv:2612.14202 | part | runtime mixed-precision KV backend, step 3
2026.findings-acl.201 | part | joint KV quantization and eviction search, step 3
acl:2026.findings-acl.201 | part | same offline search, step 3
ACL:2026.findings-acl.201 | part | same offline search, step 3
OpenReview:Ha1JYBbjAn | part | per-head KV sensitivity, step 1
OpenReview:b47jrUdTcU | part | recurrent signals for KV retention, step 2
rStation:kv_cache_pareto_frontier/1 | part | one-time page upgrades, step 3
arXiv:2402.02750 | part | fixed residual window demotion, step 3
arXiv:2610.11245 | different | read precision leaves stored bytes unchanged
arXiv:2607.16184 | part | expert-weight precision trades against growing KV, step 3
arXiv:2612.17776 | different | hybrid prefix reuse and recomputation
arXiv:2611.26153 | different | state migration scheduling
arXiv:2611.35589 | part | Fisher-weighted knapsack, step 3
arXiv:2609.25916 | part | distortion-aware multiple-choice knapsack, step 3
arXiv:2605.18475 | part | global mixed-precision optimization, step 3
arXiv:2607.00686 | part | adjoint-weighted space-time refinement, step 2
arXiv:2611.26322 | part | future quantity-of-interest error estimation, step 2
```

# Claude: GO
```
VERDICT: GO — nobody has measured what a time-varying, survival-weighted joint KV+state width schedule gains over the best static per-head joint allocation at a hard cap (size unknown). That comparison is the first measurement to make.

Steps: (1) per unit (GDN head, KV block) and lowering time, measure the output damage still to come; (2) weight it by P(text still running); (3) hold each head's forgetting equal across widths; (4) ILP over lowering times, with bytes ≤ cap at every token.

Closest works (full text opened unless marked):
- PM-KVQ, arXiv 2505.18610 (2025-05, v2 2026-07), https://arxiv.org/html/2505.18610v2. §3.1: "Once the memory budget is fully utilized, we apply a bit-width shrinking strategy" (16→8→4→2). §3.2 Eq. 5–8: an integer program over per-block sensitivity s_{i,b}, solved with CVXPY. Shares the lowering over time, the IP and the memory budget. Differs at steps 1, 2, 4: the budget comes from max context length, the sensitivity is a static first-order gradient term, no future or length weighting, per transformer block not per head, and no recurrent state.
- Joint KV-Cache and Recurrent-State Quantization, arXiv 2611.38968 (2026-11), html. Eq. 14: b_kv|KV|(T)+b_s|S| ≤ B, "measured on a grid rather than by solving" it. §6.3: "the state should be the last memory to lose bits at long context, and the KV cache the first" (a rule, not a schedule). Table 1: KV4+S8 reaches 40% of bf16 memory at ΔNLL ≈ 0. Shares the joint cap. Differs at steps 1, 2, 4: one uniform width per memory, no per-head choice, no timing.
- Low-Bit Recurrent States, arXiv 2609.30950 (2026-09), html. §3: per-head width weight c_i = Γ̂_i·R̃_i², a decay-based observability Gramian (this is future damage for the state). Widths are updated "at each write-back". Excess NLL is 3.3–27.9× lower than baselines at 4 bits. Shares step 1 (state side) and step 3. Differs at steps 2 and 4: no KV, no length probability.
- Geodesia-KV, arXiv 2608.23599 (2026-08), html. §3.2: "Once a block exits the recent window … its assigned precision becomes immutable." Shares one-way demotion. Differs at steps 1, 2, 4: score is past attention mass, no per-step cap, no state.
- QBitDelta, Research Square rs-12098009. Seen only in a search listing; the page body would not open. Per-head GDN bits from "error survival" up to later queries, fixed across requests, for state checkpoints.

Ids from the files:
2505.18610 (both entries) part (1,2,4) | 2611.38968 part (2,4) | 2609.30950 part (2,4) | 2608.23599 part (1,4) | 2603.08727 ARKV part (1: score from past attention, per layer, no optimizer) | 2612.18060 part (no damage score) | 2611.29497 part (1) | 2510.01290 part (1) | 2502.04420 different (static) | 2512.01953 different (static grid) | 2611.35589 different (weights) | 2208.11580 different (static DP) | 2610.15139 / NeurIPS-LCFM-173810 part (layer allocation "worth no more than dropping the state" at 32K) | 2612.29580 part (per-head fp32, no schedule) | 2610.29545 PACE different (when to round, not width) | 2612.07603 different | 2609.02029 different (KV length, not precision) | 2607.16892, 2603.10335, 2607.05316 part (step 2 only: length prediction, used for reservation or probes, not for widths) | 2609.07966 MetaKV part (one choice at admission) | 2610.25431, 2509.08315 different (eviction) | rStation/1 different | 2604.12374, 2606.15007 different.

Is the need real: yes. Long-CoT generation outgrows a fixed cap. PM-KVQ reports up to 8% higher reasoning accuracy at matched memory from progressive shrinking alone (note on file). Serving stacks today use one fixed KV dtype and a bf16/fp32 state. Research practice is either PM-KVQ-style shrinking (KV only) or a static joint grid. Two cautions:
- 2611.38968 finds the two memories "can be allocated almost independently". Their interaction, the reason for one joint search, may be small.
- 2610.15139 finds a learned state allocation worth little at 32K.

What a plan must beat: PM-KVQ's shrink-on-full plus block IP, extended to GDN heads. On the state side, use 2609.30950's decay-Gramian per-head widths. Add the best static point of the joint grid in 2611.38968 (KV4+S8). Score all at equal measured peak bytes on generated-answer accuracy.

Not opened in full: QBitDelta (listing only), and all on-file notes not named above.
```

Sources: [PM-KVQ](https://arxiv.org/html/2505.18610v2) · [Joint KV+State](https://arxiv.org/html/2611.38968) · [Low-Bit Recurrent States](https://arxiv.org/html/2609.30950) · [Geodesia-KV](https://arxiv.org/html/2608.23599) · [ARKV](https://arxiv.org/html/2603.08727v1) · [QBitDelta](https://www.researchsquare.com/article/rs-12098009/v1) · [RDKV](https://arxiv.org/pdf/2605.08317) · [SuBitKV](https://arxiv.org/pdf/2612.15740) · [KV4-RL](https://arxiv.org/pdf/2610.14448) · [ARES](https://arxiv.org/html/2510.13668v1) · [HeadWiseKV](https://arxiv.org/pdf/2609.02029)

