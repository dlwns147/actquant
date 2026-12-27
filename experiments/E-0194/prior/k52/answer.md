# Codex: GO
```text
VERDICT: GO — Whether dynamically exchanging recurrent-state precision for KV precision improves generated-answer accuracy over a length-conditioned, separately optimized split at equal peak memory remains unmeasured (size unknown).

Steps
1. Estimate remaining damage for each head and candidate width.
2. Retain efficient state transitions on the lower convex hull.
3. On memory pressure, price each transition using fixed state bytes or current-length KV bytes.
4. Demote the cheapest eligible transition across both memories, repeating until feasible. State widths emerge from these decisions.

Closest full texts

Shin, November 2026
https://arxiv.org/pdf/2611.38968
§2: “We therefore use uniform group quantization within each memory and leave the composition with intra-memory schemes to future work.”
Eq. 14 already formulates the shared length-dependent budget. §4.4 extrapolates 4K/32K memory while holding 512-token loss constant. No live head exchanges.

Huang et al., October 2026
https://arxiv.org/pdf/2610.39931
§4.2.3: “Both stages are solved by global dynamic programming”
Appendix B.2 optimizes individual recurrent heads under a nominal state budget. State widths already emerge from optimization. KV never competes.

Zuo et al., May 2026, revised June
https://arxiv.org/pdf/2605.06675
§3.3: “maintain a max-heap sorted by marginal gain”
Separate K/V head allocation already uses greedy marginal distortion. Appendix B.3 proves optimality for equal-cost bit increments.

Zhou et al., December 2026
https://arxiv.org/pdf/2612.18060
§4.3, Fig. 9: “A demotion frees the same 1.2 GB in place in about 4 ms and needs no extra memory.”
Downshift implements live KV demotion using profiled layer order. No recurrent competition.

Li, January 2000
https://www.microsoft.com/en-us/research/wp-content/uploads/2016/12/msri_jpeg.pdf
PDF p.20: “Once the R-D convex hull is calculated, the optimal R-D optimization becomes simply the search of a global R-D slope”
JPEG2000 already supplies the cross-component allocation principle.

Need and decisive comparison

Serving operators face real reclamation costs. Downshift measures 2.8 seconds of recomputation stall at 32K. Shin reports Qwen3.5-4B KV4/S6 with feedback at 55.5% GSM8K versus 60% BF16. Neither measures the proposed gain.

Compare against Shin’s length-conditioned frontier composed with GGA+PW and RateQuant, plus Downshift-style physical reclamation. Measure paired free-running accuracy, packed peak bytes including temporary buffers, and latency across crossover lengths.

Also compare exact discrete optimization. To free four bytes, a ten-byte step costing five damage beats a four-byte step costing three by ratio but loses in total damage. Convex hulls alone cannot guarantee integer optimality.

IDs — F means full text inspected, P partial text, L listing only, X browser verification blocked.

arXiv:2611.38968 | part | F — joint length-dependent split, uniform widths.
arXiv:2610.39931 | part | F — global recurrent-head allocation.
arXiv:2605.06675 | part | F — marginal K/V heap.
arXiv:2612.18060 | part | F — pressure-triggered KV demotion.
arXiv:2605.08317 | part | F — post-prefill per-head water-filling, equal K/V budgets.
arXiv:2610.18642 | part | P — offline KV budget dynamic programming.
arXiv:2609.38169 | part | P — lifetime-aware state allocation.
arXiv:2611.29497 | part | P — online KV compression utilities.
arXiv:2608.30386 | part | P — state demotion, separate KV allocation.
arXiv:2612.07603 | part | P — cached-state value per byte, active states exact.
OpenReview:Ha1JYBbjAn | part | X — K/V head sensitivity and scale timing.
OpenReview:b47jrUdTcU | different | X — hybrid KV retention.
arXiv:2608.27513 | part | L — decay-aware state precision.
arXiv:2609.30950 | part | L — propagated state distortion.
arXiv:2611.07552 | part | L — heterogeneous state-head ranks.
arXiv:2610.36617 | part | L — spectral state-rank allocation.
arXiv:2612.28739 | part | L — online state compression.
arXiv:2611.14246 | part | L — online state rank compression.
arXiv:2612.02307 | part | L — adaptive state residual.
arXiv:2610.15709 | part | L — state update preservation.
arXiv:2610.15139 | part | L — recurrent damage dynamics.
arXiv:2609.38166 | part | L — periodic state requantization.
arXiv:2612.21564 | part | L — residual KV bit allocation.
arXiv:2609.24298 | part | L — key bit/rank optimization.
arXiv:2609.02029 | part | L — hybrid KV-head residency, native state.
arXiv:2603.08727 | part | L — online KV demotion and eviction.
arXiv:2609.07966 | part | L — admission-time compression selection.
arXiv:2609.37988 | part | L — learned contextual KV choices.
arXiv:2610.25431 | part | L — layer eviction budget search.
arXiv:2509.08315 | part | L — evolutionary KV allocation.
arXiv:2502.04420 | part | L — layerwise K/V precision search.
arXiv:2506.08018 | part | L — gradient-ranked KV precision.
arXiv:2505.18610 | part | L — progressive KV quantization.
arXiv:2505.18610v2 | part | L — progressive block allocation.
arXiv:2512.19206 | part | L — query-sensitive KV precision.
arXiv:2510.01290 | part | L — thought-dependent KV precision.
arXiv:2608.23599 | part | L — graded KV rate-distortion allocation.
arXiv:2606.24033 | part | L — key distortion allocation.
arXiv:2608.14191 | part | L — transform-coding KV distortion.
arXiv:2612.22714 | part | L — calibrated key precision, fixed values.
arXiv:2611.10096 | part | L — coordinated KV precision.
arXiv:2608.28911 | part | L — semantic KV precision allocation.
arXiv:2609.33536 | part | L — runtime KV fidelity changes.
arXiv:2612.14202 | part | L — mixed-precision KV execution.
arXiv:2610.05685 | part | L — precision versus retained entries.
arXiv:2610.03007 | part | L — future-read eviction damage.
arXiv:2612.16389 | part | L — heterogeneous streaming KV coding.
arXiv:2610.19605 | part | L — mixed-precision keys.
OpenReview:yjr2jX41qO | part | L — channel-level precision.
arXiv:2606.08635 | different | L — transfer precision.
arXiv:2610.14754v2 | different | L — state predicts KV eviction.
arXiv:2612.17776 | part | L — joint prefix-cache resource decisions.
arXiv:2610.41508 | different | L — checkpoint placement.
arXiv:2611.26153 | different | L — migration scheduling.
arXiv:2612.06276 | part | L — joint state/KV element accounting.
arXiv:2512.01953 | part | L — weight versus KV memory frontier.
2026.eacl-industry.9 | part | L — same systems frontier.
ACL:2026.eacl-industry.9 | part | L — same systems frontier.
doi:10.18653/v1/2026.eacl-industry.9 | part | L — same systems frontier.
arXiv:2605.18475 | part | L — arbitrary-budget weight allocation.
arXiv:2611.35589 | part | L — sensitivity-based compression rates.
arXiv:2609.33923 | part | L — budget-targeted sensitivity allocation.
arXiv:2608.30564 | part | L — hierarchical weight allocation.
arXiv:2611.28318 | part | L — equal-byte weight selection.
arXiv:1811.08886 | part | L — hardware-constrained precision search.
rStation:kv_cache_pareto_frontier/1 | part | L — selective KV page upgrades.
rStation:kv_cache_pareto_frontier/4 | different | L — sparse reads.
rStation:kv_cache_pareto_frontier/8 | part | L — hybrid memory frontier.
rStation:kv_cache_pareto_frontier/9 | part | L — recurrent crossover cost measurement.
```

# Claude: GO
```
VERDICT: GO — size unknown. Nobody has measured how much a per-head state+KV queue whose exchange shifts with length gains over the best published uniform split (KV4+S6 with error feedback at 32 % of bf16: +0.044 nats, GSM8K 0.555 vs 0.600, arXiv:2611.38968 §6.3). That comparison at an equal packed peak is the first measurement.

Steps: (1) per-head damage of each next width step, measured on the lower hull; (2) bytes freed, fixed for a state head, proportional to tokens held for a KV head; (3) when memory is full, take the step with the least damage per byte; (4) state widths come out of the search.

Closest works (full text opened unless marked):
- arXiv:2611.38968 (2026-11). Same two memories, one shared budget, crossover 768 tok. Differs at steps 1 and 3: "use uniform group quantization within each memory"; split read off a measured grid; "the two errors add almost exactly, so the budget can be split per memory rather than searched jointly"; §7.2 "We leave a mixed-precision scheme to future work." Fixed per run, not online.
- PM-KVQ arXiv:2505.18610v2 (2026-07). Step 3 for KV only: "Once the memory budget is fully utilized, we apply a bit-width shrinking strategy" 16>8>4>2. Final width per block comes from an offline integer program on gradient×error (Eqs. 6–8). No recurrent state, no per-head.
- Gossamer arXiv:2611.29497 (2026-11). Over the cap, Eq. 8 takes argmax over evict/merge/quantize utilities. Utilities are not per byte; KV only.
- ARKV arXiv:2603.08727 (2026-03). BF16/FP8/evict under a token cap, per layer and token. Not per byte; no state.
- Seen as abstract only: DAMP 2608.27513, 2609.30950 and DASC 2608.30386 (state-only, no KV in the budget). RateQuant 2605.06675 and 2605.22416 (KV/SSM pool migration) seen in a listing only.

Ids from the files:
2611.38968 part (steps 1,3) | 2505.18610v2 part (step 3, KV only) | 2611.29497 part (no bytes, no state) | 2603.08727 part (same)
Ha1JYBbjAn part (per-head KV precision, no state) | 2609.24298 KV-COBRA part (DP over KV bits, KV only) | 2608.23599 part (one-way page demotion, KV only)
2609.02029 different (token windows, state kept native) | 2610.25431, 2509.08315 different (eviction budgets, fixed precision)
2612.28739, 2611.07552, 2610.15709, 2610.15139 different (state only)
2609.25916 CASA, 2509.12019 AMQ, 2611.28318 different (MCKP/search over weights)
2612.21564, 2609.07966, 2610.19605, rStation/1 different

Need: real. Serving engines split a hybrid's memory into a fixed KV pool and a state pool (SGLang `--mamba-full-memory-ratio`; TensorRT-LLM falls back to half the max length). The byte ratio between the two moves with length, and no engine trades precision between them. The open note on 2611.38968 asks for exactly this: per-head allocation at a matched packed peak.

Caveats: the queue itself is the classic greedy convex-hull (MCKP) bit allocation, so the novelty is in what it is applied to, not the solver. Additivity (2611.38968) predicts little gain at the level of whole memories. Any gain must come from differences between heads. If per-head damage is roughly uniform, the result collapses to "KV first, state last."

Compare against: uniform KV4+S6 with error feedback (2611.38968) at the same packed peak. Also against PM-KVQ-style offline integer allocation of per-block KV widths with the state held at its best uniform width.
```

Sources:
- [arXiv:2611.38968 (html)](https://arxiv.org/html/2611.38968v1)
- [PM-KVQ](https://arxiv.org/html/2505.18610)
- [Gossamer](https://arxiv.org/html/2611.29497)
- [ARKV](https://arxiv.org/html/2603.08727)
- [DAMP](https://arxiv.org/abs/2608.27513)
- [2609.30950](https://arxiv.org/abs/2609.30950)
- [DASC](https://arxiv.org/abs/2608.30386)
- [RateQuant](https://arxiv.org/pdf/2605.06675)
- [2605.22416](https://arxiv.org/html/2605.22416v1)
- [SGLang unified memory](https://docs.sglang.io/docs/advanced_features/unified_memory)
- [TensorRT-LLM KV cache](https://nvidia.github.io/TensorRT-LLM/features/kvcache.html)

