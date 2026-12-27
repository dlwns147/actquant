# Codex: GO
```text
VERDICT: GO — Whether interleaving recurrent-head and KV-block precision reductions improves answer accuracy over independently optimized allocations at identical peak memory remains unmeasured. Size unknown.

THE DECISION
1. Estimate downstream output damage and actual bytes released by each candidate reduction.
2. Compare marginal damage per byte across both memories.
3. During generation, execute reductions as KV grows, permitting successive intermediate head widths while preserving learned decay parameters.
4. Enforce the shared physical memory cap throughout.

CLOSEST FULL TEXTS

Shin, Joint KV-Cache and Recurrent-State Quantization, November 2026
https://arxiv.org/pdf/2611.38968
§4, Eq. 14 and following paragraph: “We answer it by measuring L on a grid of (bkv,bs) pairs and reading off the Pareto frontier”.
Already optimizes the joint budget. Each grid point uses a pair of widths. No within-generation competition between individual cuts.

Low-Bit GDN Recurrent-State Quantization, October 2026
https://arxiv.org/pdf/2610.39931
Appendix B, p.17: “Inference uses the frozen bit widths and pivots for each configuration.”
GGA estimates candidate head damage globally. Table 1 reports Qwen3.5-4B macro scores of 50.92 for GGA@4 and 69.83 with PW-S8. The sliding window adds storage.

Geodesia-KV, August 2026
https://arxiv.org/pdf/2608.23599
§3.2: “Demotion of a block is allowed from 16 down to 4”.
Causal, irreversible KV allocation. Table 2 reports PG-19 perplexity 15.490 versus KIVI-4’s 15.475 at approximately five resident bits. No recurrent allocation.

Downshift, December 2026
https://arxiv.org/pdf/2612.18060
§3.4: “it demotes the requests that free the most blocks until the shortfall is covered.”
Implements physical reclamation during decoding. Selects requests by capacity and eligibility, without joint head-level damage estimates.

MultiAlloc, October 2026
https://arxiv.org/pdf/2610.18642
§3, p.3: “we aim to determine a static quantization policy”.
Profiles degradation and trades layer precision against token preservation. Table 1 reports 46.35 versus PM-KVQ 44.95 at 423 MB. KV only.

FILE SCREEN
Full texts above. Remaining classifications rely on supplied listings unless marked abstract. No selected PDF failed to open.

arXiv:2611.38968 | part | Joint static width grid.
arXiv:2610.39931 | part | Frozen gradient-aware head allocation.
arXiv:2608.23599 | part | Monotone KV block reductions.
arXiv:2612.18060 | part | Runtime KV reclamation.
arXiv:2610.18642 | part | Offline KV allocation.
arXiv:2608.27513 | part | Offline decay-aware channel protection, abstract.
arXiv:2609.38169 | part | Propagated recurrent readout damage.
arXiv:2609.30950 | part | Gramian-weighted state error.
arXiv:2612.29580 | part | Protects slow-forgetting heads.
arXiv:2611.07552 | part | Heterogeneous recurrent ranks.
arXiv:2608.30386 | part | Decay-aware checkpoint compression.
arXiv:2610.36617 | part | Spectral state rank allocation.
arXiv:2612.12939 | part | Memory-length-aware state pruning.
arXiv:2612.02307 | part | Adaptive state residual allocation.
arXiv:2612.01267 | part | Equal-storage state precision comparisons.
arXiv:2609.38166 | part | Periodic state requantization.
arXiv:2610.29545 | part | Periodic state encoding.
arXiv:2610.15709 | part | Preserves recurrent updates.
arXiv:2610.15139 | different | Scale feedback mechanism.
NeurIPS2026-LCFM-173810 | different | Same scale-feedback study.
NeurIPS2026:173810 | different | Same scale-feedback study.
arXiv:2611.01864 | different | Rounding-error accumulation.
arXiv:2611.40077 | different | Changes forgetting rates.
arXiv:2611.12127 | different | Diagnoses recurrent precision damage.
arXiv:2611.26153 | different | Migration and checkpoint scheduling.
arXiv:2612.17776 | different | Hybrid prefix-cache scheduling.
arXiv:2610.14754v2 | part | Recurrent signals guide KV eviction.
arXiv:2610.14754 | part | Same KV eviction method.
OpenReview:b47jrUdTcU | part | Hybrid-informed KV retention.
arXiv:2609.02029 | part | Budgeted KV head residency.
arXiv:2603.08727 | part | Online KV demotion and eviction.
arXiv:2505.18610v2 | part | Progressive blockwise KV precision.
arXiv:2505.18610 | part | Earlier progressive KV method.
arXiv:2611.29497 | part | Online utility-based KV actions.
arXiv:2612.14202 | part | Runtime mixed-precision KV policies.
arXiv:2605.08317 | part | Joint KV eviction and quantization, abstract.
arXiv:2605.06675 | part | Separable rate-distortion allocation.
arXiv:2502.04420 | part | Offline layerwise KV sensitivity.
arXiv:2506.08018 | part | Gradient-guided KV precision.
arXiv:2610.19605 | part | Key precision from pair norms.
arXiv:2612.22714 | part | Query-calibrated KV damage.
arXiv:2512.19206 | part | Query-aware KV precision.
arXiv:2608.28911 | part | Semantic KV precision.
arXiv:2510.01290 | part | Thought-dependent KV compression.
arXiv:2611.10096 | part | Coordinated KV allocation across agents.
arXiv:2609.24298 | part | Joint KV bit and rank choices.
arXiv:2610.05685 | part | Decode-time precision versus retention.
arXiv:2610.06479 | part | Future-logit damage for eviction.
arXiv:2610.22130 | part | Output perturbation for eviction.
arXiv:2605.03562 | part | Model-visible KV distortion.
OpenReview:Ha1JYBbjAn | part | Per-head KV precision interactions.
arXiv:2610.11245 | different | Changes fetched bits, retains storage.
arXiv:2609.07966 | part | Admission-time configuration selection.
arXiv:2607.16184 | part | Runtime weight/KV budget competition.
arXiv:2605.18475 | part | Global mixed-precision optimization.
arXiv:2611.35589 | part | Fisher-guided weight allocation.
arXiv:2611.28318 | part | Equal-byte precision selection.
arXiv:2609.33923 | part | Sensitivity-based budget allocation.
rStation:kv_cache_pareto_frontier/1 | part | Hybrid KV page precision.
rStation:kv_cache_pareto_frontier/9 | part | Recurrent-state cost crossover.

NEED AND COMPARATOR

Hybrid serving operators face a real choice. Shin §6.3 reports 55.5% versus 60.0% GSM8K accuracy at KV4/S6 with feedback, statistically inconclusive (p=.31). Its 13.6 MB cache figure excludes a 25.2 MB active residual, calculated from §§4–5.

Compare against the best static joint split using GGA+PW and adaptive KV demotion, plus Shin’s feedback frontier. Charge residuals, windows, scales and conversion workspace. First measure paired long-generation accuracy at identical packed peak bytes, including separate ablations for interleaving and intermediate widths. Existing results establish neither gain.
```

# Claude: GO
```
VERDICT: GO — Nobody has measured how much a peak-capped schedule that moves KV blocks and GDN state heads through intermediate widths gains or loses against the best static joint allocation on a hybrid (size unknown); that comparison is the first measurement.

Closest works (full text opened as arXiv HTML; the PDFs would not parse):
- PM-KVQ, arXiv:2505.18610v2 (2026-07): §3.1 "Once the memory budget is fully utilized, we apply a bit-width shrinking strategy… 16, 8, 4, and 2 bits". The block widths come from an integer program over first-order sensitivity (Eq. 5–8). Same as yours: measured damage per cut, a schedule through intermediate widths, a budget. Differs: KV only, dense models. Memory matches only after the final width is reached (§C.3). Progressive gains up to 8% over KIVI (Table 2); block allocation adds only 0.84%.
- Joint KV-Cache and Recurrent-State Quantization, arXiv:2611.38968 (2026-11): §4.5 "Given a total memory budget B… for the two caches" is answered on a (b_kv, b_s) grid. Same: joint cap and per-cut damage on Qwen3.5. Differs: uniform widths that never change. §6.3 says the state "should be the last memory to lose bits", as advice only. Mixed precision is left to future work (§7.2).
- Low-Bit Recurrent States in Hybrid LMs, arXiv:2609.30950 (2026-09): §3 updates per-head widths at each write-back from decay statistics (EMA span 64) under a fixed layer mean. Same: state heads change width during decode, with decay left fixed. Differs: no KV in the budget, no peak cap.
- GGA+PW, arXiv:2610.39931 (2026-10): App. B.5 "the bit width of every head are frozen"; the budget excludes "full-attention KV caches". §6 lists "joint optimization of window maintenance and global precision allocation" as future work.

Ids from files:
2611.38968 part (static uniform) | 2505.18610(v2) part (KV only) | 2603.08727 ARKV part (token BF16/FP8/evict, KV only) | 2608.23599 Geodesia-KV part (one-way page demotion, KV only) | 2612.18060 Downshift part (dynamic KV precision, no state) | 2609.33536 ElasticKV part (pressure-driven fidelity, KV) | 2611.29497 Gossamer part (cap-triggered quantize/evict, KV) | 2609.07966 MetaKV part (one choice at admission) | 2612.07603 Run-Exact part (state precision by run/rest, not by cap) | 2610.29545 PACE part (static mixed heads) | 2208.11580 OBC part (measure widths, then DP; static weights) | 2609.24298 KV-COBRA part (static) | 2512.01953 / eacl-industry.9 KV Pareto part (static sweep) | 2026.findings-acl.201 HqeKV part (KV only) | OpenReview:Ha1JYBbjAn part (static per-head KV) | 2607.16184 PagedWeight part (runtime precision vs KV, MoE weights) | 2611.07552 SPARE part (static per-head rank) | 2611.40077 Forget-Faster different (changes decay) | 2609.02029 HeadWiseKV different (windows) | 2610.14754 GateSight different (eviction) | 2612.28739 FastRebase different (rank) | 2610.15709 BDR different (rounding) | 2609.37988 KV-Kaizen different (trained selector) | 2611.35589 different (weights).

Is the need real? Yes. In a hybrid the KV cache grows while the state stays fixed. A static plan sized for the final length leaves bytes unused early. SGLang already resizes its Mamba and KV pools under one budget, but not their precision. Today practitioners pick one static (b_kv, b_s) pair, or GGA-style frozen head widths plus 4-bit KV. Caution: in 2611.38968, a 4-bit state costs about 1 nat against 0.03 for 4-bit KV, and "Reasoning is bounded by the state" (§6.6). The gain may come almost entirely from keeping the state wide, which a static plan already does.

Strongest baseline to compare with: the best static joint plan at equal measured peak (GGA+PW state with K4 KV, i.e. the 2611.38968 grid with per-head state widths). On the KV side, add PM-KVQ-style progressive shrinking with integer-program allocation.

Seen only in a search listing: QBitDelta (researchsquare rs-12098009), DAMP 2608.27513, SGLang elastic pools (pytorch.org blog).
```

Sources: [2611.38968](https://arxiv.org/html/2611.38968), [PM-KVQ](https://arxiv.org/html/2505.18610v2), [2609.30950](https://arxiv.org/html/2609.30950), [2610.39931](https://arxiv.org/html/2610.39931), [QBitDelta](https://www.researchsquare.com/article/rs-12098009/v1), [DAMP](https://arxiv.org/pdf/2608.27513), [SGLang hybrid blog](https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/), [ARKV](https://arxiv.org/html/2603.08727v1)

