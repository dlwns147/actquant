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