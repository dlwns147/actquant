```text
VERDICT: GO — Whether scoring actual buffered rounding errors changes which memory to cut next and improves completed-answer accuracy at equal peak memory remains unmeasured, size unknown.

The proposed steps are (1) accumulate recurrent writes and round on flush, (2) estimate their effect on subsequent token predictions, (3) compare incremental damage per byte across recurrent heads and KV layers, and (4) act when growing KV exhausts memory.

Closest published work

[PACE](https://arxiv.org/pdf/2610.29545), October 2026, §3.1. “Under a decode buffer the state is advanced once per flush, and the period is the number of tokens the buffer holds.” Section 5 ranks heads by retained rounding error once per checkpoint. This already covers buffered rounding and mixed state precision.

[GGA+PW](https://arxiv.org/pdf/2610.39931), October 2026, §4.2. “Gradients and candidate costs are used only for offline calibration”. Equation 8 weights rounding errors by future loss sensitivity. Algorithm 1 explicitly says “Encode and write back old at every step”. Its eight-write sliding window differs materially from flushing eight together.

[Shin](https://arxiv.org/pdf/2611.38968), November 2026, §4. “We answer it by measuring L on a grid of (bkv,bs) pairs”. This already solves the uniform joint allocation problem empirically. Figure 4 extrapolates memory with length using loss measured at 512 tokens.

[PM-KVQ](https://arxiv.org/pdf/2505.18610v2), May 2025, §3.1. “Once the memory budget is fully utilized, we apply a bit-width shrinking strategy to accommodate more tokens”. Its decisions concern KV alone.

[RateQuant](https://arxiv.org/pdf/2605.06675), May 2026, Appendix B.3. “Since gains are decreasing per head, this forms a polymatroid [28] and greedy is optimal.” Marginal allocation already exists for KV. That guarantee needs rechecking for interacting recurrent and KV errors.

Need and decisive comparison

Hybrid serving engineers genuinely face this choice. Shin’s Qwen3.5-4B joint configuration reaches 40% of original storage versus 70% for either memory alone at 512 tokens. GGA Table 1 improves seven-task accuracy from 63.67% to 69.83% over STEP with PW at nominal four bits. Neither measures the proposed gain.

Compare against a calibrated joint search over GGA state allocations and PM-KVQ schedules using identical codecs, plus PACE’s retained-error ranking. First measure how often the proposed score reverses their next cut and whether those reversals improve naturally completed correct answers on fresh paired generations at measured packed peak, including buffers. Resolve the sliding-window versus batch-flush discrepancy before attributing gains to allocation.

File screening follows. IDs without a full-text link above are listing-only unless marked opened. No attempted full text was inaccessible.

arXiv:2610.39931 | part | Future-loss-weighted state allocation, sliding writes, frozen widths.
arXiv:2610.29545 | part | Periodic flush and retained-error head allocation.
arXiv:2611.38968 | part | Joint uniform precision grid.
arXiv:2505.18610v2 | part | Progressive KV cuts under pressure.
arXiv:2505.18610 | part | Same PM-KVQ work.
arXiv:2605.06675 | part | Marginal KV bit allocation.
arXiv:2609.38169 | part | Opened, propagated state error and offline lifetime allocation.
arXiv:2608.27513 | part | Opened, decay-guided state precision.
arXiv:2609.38166 | part | Buffered periodic state quantization.
arXiv:2610.13778 | part | Buffered input replay and state update precision.
arXiv:2610.15709 | part | Preserves individual writes and periodically merges bypass.
arXiv:2609.30950 | part | Future readout-weighted state error.
arXiv:2610.15139 | part | Scale feedback and downstream state damage.
NeurIPS2026-LCFM-173810 | part | Same scale-feedback study.
arXiv:2611.01864 | part | Temporal reinforcement of rounding errors.
arXiv:2609.39185 | part | Changes state rounding to reduce prediction divergence.
arXiv:2609.04490 | part | Recurrent write-back error propagation outside language models.
arXiv:2611.12127 | part | State rounding changes reasoning length and accuracy.
arXiv:2612.29580 | part | State rounding stalls generation.
arXiv:2604.12374 | part | Stochastic rounding mitigates recurrent verbosity.
arXiv:2611.40077 | different | Opened, changes forgetting rather than precision.
arXiv:2612.28739 | part | Per-head rank selection and recent association buffering.
arXiv:2611.07552 | part | State projection and readout distortion.
arXiv:2608.30386 | part | Decay-based checkpoint compression.
arXiv:2611.36893 | part | Compresses recurrent changes for checkpoints.
arXiv:2610.36617 | part | Spectral allocation across state subspaces.
arXiv:2612.02307 | part | Adaptive recurrent residual storage.
arXiv:2612.07603 | different | Compresses inactive states.
arXiv:2611.14246 | different | Recurrent SVD compression.
arXiv:2609.33051 | different | Preserves full writes and compresses reads.
arXiv:2608.23599 | part | Opened, causal rate-distortion KV demotion.
arXiv:2610.18642 | part | Opened, gradient-weighted static KV budget optimization.
arXiv:2603.08727 | part | Online KV demotion and eviction under capacity.
arXiv:2612.18060 | part | Dynamic physical KV reclamation.
arXiv:2612.14202 | part | Runtime mixed-precision KV policy infrastructure.
arXiv:2611.29497 | part | Utility-based constant-budget KV management.
arXiv:2605.08317 | part | Joint KV eviction and precision allocation.
arXiv:2609.24298 | part | Joint KV bit and rank allocation.
arXiv:2610.06479 | part | Future-logit divergence guides KV eviction.
arXiv:2506.08018 | part | Gradient-guided KV layer precision.
arXiv:2502.04420 | part | Sensitivity-guided KV precision search.
arXiv:2612.22714 | part | Query-weighted KV distortion.
arXiv:2611.10096 | part | Coordinated KV precision across agents.
arXiv:2610.25431 | part | Searches layer cache budgets.
arXiv:2609.02029 | part | Hybrid per-head KV residency.
arXiv:2606.24033 | part | Position-aware KV bit allocation.
arXiv:2610.19605 | part | Mixed key precision by channel saliency.
arXiv:2512.19206 | part | Query-aware KV precision.
arXiv:2501.19392 | part | Adaptive KV quantization.
arXiv:2608.28911 | part | Semantic KV precision selection.
arXiv:2610.05685 | part | Trades KV precision against retained count.
arXiv:2610.11245 | different | Changes read precision while retaining stored bits.
OpenReview:Ha1JYBbjAn | part | Scale timing changes per-head precision sensitivity.
OpenReview:yjr2jX41qO | part | Channel-wise KV precision.
arXiv:2402.02750 | part | Buffered asymmetric KV quantization.
rStation:kv_cache_pareto_frontier/1 | part | Selective equal-budget KV page upgrades.
rStation:kv_cache_pareto_frontier/4 | different | Sparse reads from retained KV.
rStation:kv_cache_pareto_frontier/9 | different | Measures recurrent crossover in serving cost.
arXiv:2610.14754v2 | part | Recurrent signals guide KV eviction.
OpenReview:b47jrUdTcU | part | Recurrent update signals guide KV retention.
arXiv:2612.23920 | different | Intervenes on recurrent-to-KV information transfer.
arXiv:2609.27470 | part | Recurrent state guides KV eviction.
arXiv:2605.18475 | part | Global mixed-precision allocation under arbitrary budgets.
arXiv:2611.35589 | part | Fisher-guided compression allocation.
arXiv:2609.33923 | part | Estimated distortion guides mixed precision.
arXiv:2609.01587 | different | Global weight precision restoration.
arXiv:1811.08886 | part | Hardware-constrained precision search.
2026.eacl-industry.9 | part | Joint weight and KV memory frontier.
doi:10.18653/v1/2026.eacl-industry.9 | part | Same weight and KV frontier.
ACL:2026.eacl-industry.9 | part | Same weight and KV frontier.
```