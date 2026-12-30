# Codex: GO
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

# Claude: GO
```
VERDICT: GO — no published work measures damage under a buffered state write rule, or ranks cuts to recurrent-state and attention-cache precision by damage per byte freed at runtime. Size unknown: the first measurement is ours (arm X) against G, N and S at an equal cap.

Closest works (full text opened, except where marked)
- GGA+PW, arXiv 2610.39931 (2026-10): https://arxiv.org/html/2610.39931v1
  Shares the write queue and a gradient-weighted per-head cost solved by DP.
  Differs on the damage step: Eq. 8 costs per-step rounding on reference snapshots, "The old state is updated and quantized at every step" (§4.3.2). It has no queue term.
  Differs on scope: KV is excluded ("weights, full-attention KV caches… excluded", App. B.5). Allocation is offline ("used only for offline calibration", §4.2.3).
  Table 1, 4B @44: 69.83 vs 63.67 (STEP+PW). Only the HTML opened, and only its first 100k characters were read; the PDF would not open.
- PM-KVQ, arXiv 2505.18610 (2025-05, ICLR 2026): https://arxiv.org/html/2505.18610v1
  Shares the "when memory fills, cut" step: "Once the memory budget is fully utilized, we apply a bit-width shrinking strategy" (§3.1).
  Shares the gradient-weighted cost s_{i,b} with a 0/1 integer program (Eqs. 5–8).
  Differs: it covers KV only, whole blocks, with no state and no write rule. Table 2: AIME24 40.00 vs 32.08 for KIVI.
- Joint KV-cache and state quantization, arXiv 2611.38968 (2026-11): https://arxiv.org/html/2611.38968v1
  Shares one budget over state and KV.
  Differs: widths are uniform ("We leave a mixed-precision scheme to future work", §7.2). The split is read off a measured grid (§4.5), with no buffering and no runtime change. It claims the two memories "can be allocated almost independently" (§7.1), which is a result our plan must test against.
- LeapQuant, arXiv 2609.38166 (2026-09): https://arxiv.org/html/2609.38166
  Shares buffered writes, rounded "only once per 16-token window" (Fig. 3). Its error recursion is Eq. 9 and is qualitative only.
  Differs: no allocation, no KV, no runtime change ("cap the number of concurrent requests", App. D).
- DAMP, arXiv 2608.27513 (2026-08): static per-channel state precision, no buffering, KV not allocated (§5.1).

Ids from the files
- 2610.39931: part (damage step)
- 2505.18610 / PM-KVQ arm: part (no state)
- 2611.38968: part (uniform widths)
- 2609.38166: part (no allocation)
- 2610.29545 PACE: part (buffer, no allocation)
- 2609.38169 STEPQuant: part (per-step error propagation only)
- 2610.15709: part (write-only criterion)
- 2610.15139: part (per layer, teacher-forced)
- 2611.01864: part (error accounting, no allocation)
- 2612.12939: part (GGA calibration window)
- 2612.28739: part (head rank, state only)
- 2611.07552: part (state ranks, no KV)
- 2609.02029: part (per-head KV, state native)
- 2502.04420: part (KV only)
- 2610.19605: part (keys only)
- 2603.08727: part (demote under a cap, KV only)
- 2612.18060: part (KV only)
- 2611.29497: part (KV actions)
- 2609.07966: part (chosen at admission)
- 2611.35589: part (weights)
- 2611.12127, 2612.29580, 2604.12374, 2606.15007, 2510.10964, carrykernel, 2607.16892, Q-Mamba: different (cost step)
- All other ids: different (no allocation step)

Is the need real?
Yes. Serving hybrids at a hard cap means deciding where bits come off. Today people use a static GGA table for the state with KV fixed, or PM-KVQ for KV with the state left at BF16, or uniform widths as in 2611.38968.

Strongest method to compare with
GGA+PW with DP over the bytes left beside the KV (arm G), plus PM-KVQ shrinking (arm N).

Settings
- PM-KVQ steps 16>8>4>2 in the paper; ours 4>3>2 (inherited, from you). Its gain of up to 8 points was measured at 2 bits.
- Write queue: GGA uses m=8 (inherited). LeapQuant uses p=16 with a BF16 buffer; 16 vs 1 lowers state error 100× (Fig. 3).
- GGA keeps 32 FP16 pivot heads (App. B.1); our menu has none.
- 2611.38968 shows error feedback matters: 4-bit state .045→.345 on GSM8K. Ours leaves it out (inherited).
- PM-KVQ calibrates long keys with positional interpolation; ours does not.
- No published work sets the others (items, cap, exact window, signs, metric) otherwise.

Seen only in a listing: DASC (2608.30386), Run Exact Rest Compressed (2612.07603), the hybridquant repo.
```

Sources:
- https://arxiv.org/html/2610.39931v1
- https://arxiv.org/html/2505.18610v1
- https://arxiv.org/html/2611.38968v1
- https://arxiv.org/html/2609.38166
- https://arxiv.org/html/2608.27513
- https://github.com/skytinstone/hybridquant
- https://arxiv.org/pdf/2608.30386
- https://arxiv.org/pdf/2612.07603

