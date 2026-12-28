```text
VERDICT: GO — Whether reallocating precision across running requests and both memory types preserves more correct answers at a fixed physical capacity remains unmeasured; size unknown.

The length crossover is published. The open decision is which running request and head should actually surrender memory.

1. Observe the allocation shortfall, resident lengths and current head precisions.
2. Estimate subsequent damage from each possible one-step precision reduction.
3. Divide by physically reclaimable bytes and rank across requests, KV and recurrent heads.
4. Reclaim enough memory, continue decoding and repeat. Test whether long requests preferentially surrender KV and short requests state. Byte scaling alone cannot establish that ordering because damage also varies.

Closest full texts

[Joint KV-Cache and Recurrent-State Quantization](https://arxiv.org/pdf/2611.38968), November 2026, §6.3: “the state should be the last memory to lose bits at long context, and the KV cache the first.” Qwen3.5-4B crosses at 768 tokens. Crucially, §5, p.6: “the loss is held at its 512-token value.” The long-context frontier extrapolates bytes. No competing requests.

[Downshift](https://arxiv.org/pdf/2612.18060), December 2026, §3.4: “it demotes the requests that free the most blocks until the shortfall is covered.” This follows a single-request feasibility search. Real online reclamation across running requests, KV only, without marginal quality ranking.

[COMIXKV](https://arxiv.org/pdf/2611.10096), November 2026, §3: “Sealed blocks contribute to memory cost but not the prospective objective because their precision cannot change.” Shared agent budget and sensitivity-based allocation, restricted to future KV writes.

[GGA+PW](https://arxiv.org/pdf/2610.39931), October 2026, p.5: “GGA determines head bit widths and FP16 pivots offline”. Appendix p.19 intervenes on individual running heads and replays 256 tokens. No online redistribution.

[Premix](https://arxiv.org/pdf/2612.17776), December 2026, Algorithm 2, line 13: “δ ← minᵤ∈U credit(u)/size(u)”. Joint hybrid eviction by recomputation value per byte, restricted to unpinned objects.

Need and comparison

Serving operators face real pressure. Downshift p.8 reports agentic latency-SLO misses falling from 27% with FP8 offloading to 1%. That measures scheduling benefit, leaving the proposed accuracy gain unknown.

Compare against Downshift with calibrated GGA+PW state precision, and a length-conditioned joint frontier. Replay identical mixed-length arrivals under equal packed peak bytes, including residuals and temporary storage. First measure paired final-answer accuracy and actual bytes reclaimed per intervention, then completed correct answers under the latency limit.

File IDs — full text checked unless marked L (listing only). No failed full-text opens.

arXiv:2611.38968 | part | joint budget and length crossover, static grid
arXiv:2612.18060 | part | live cross-request KV reclamation
arXiv:2611.10096 | part | shared budget, immutable historical KV
arXiv:2610.39931 | part | future-sensitive state-head allocation, offline
arXiv:2612.17776 | part | hybrid cost per byte, prefix eviction
arXiv:2612.14202 | part | shared physical KV slabs, policy infrastructure
arXiv:2609.33536 | part | mixed-fidelity execution under pressure, KV only L
arXiv:2608.23599 | part | online distortion-based KV demotion L
arXiv:2610.18642 | part | gradient-weighted KV allocation L
arXiv:2605.08317 | part | rate-distortion KV allocation L
arXiv:2605.06675 | part | separable KV bit optimization L
arXiv:2609.38169 | part | recurrent error propagation and allocation L
arXiv:2608.27513 | part | decay-sensitive recurrent precision L
arXiv:2612.29580 | part | selective state-head precision and stopping damage L
arXiv:2611.12127 | part | recurrent rounding changes generation length L
arXiv:2610.15139 | part | state sensitivity and scale feedback L
NeurIPS2026-LCFM-173810 | part | same scale-feedback mechanism L
arXiv:2610.15709 | part | preserving low-bit state writes L
arXiv:2609.30950 | part | recurrent quantization in hybrids L
arXiv:2609.04490 | part | temporal write-back damage L
OpenReview:Ha1JYBbjAn | part | headwise KV precision interactions L
arXiv:2609.02029 | part | hybrid per-head KV residency L
arXiv:2609.24298 | part | KV bit and rank allocation L
arXiv:2610.19605 | part | mixed key precision L
arXiv:2612.22714 | part | query-calibrated KV precision L
arXiv:2502.04420 | part | offline layer precision search L
arXiv:2506.08018 | part | gradient-based KV layer precision L
arXiv:2512.19206 | part | query-aware KV precision L
arXiv:2505.18610 | part | progressive KV precision L
arXiv:2505.18610v2 | part | progressive KV precision L
arXiv:2510.01290 | part | thought-dependent compression and length inflation L
arXiv:2603.08727 | part | online KV importance under capacity constraints L
arXiv:2609.07966 | part | configuration chosen at admission L
arXiv:2609.37988 | part | context-adaptive compression selection L
arXiv:2610.25431 | part | budget redistribution across layers L
arXiv:2611.29497 | part | utility-driven constant-budget KV management L
arXiv:2610.05685 | part | precision versus retained token count L
arXiv:2610.14754 | part | recurrent signals guide KV eviction L
arXiv:2610.14754v2 | part | recurrent signals guide KV eviction L
arXiv:2612.07603 | part | resting state compressed, active state exact L
arXiv:2611.14246 | part | online state rank compression L
arXiv:2612.28739 | part | online recurrent low-rank compression L
arXiv:2611.07552 | different | fixed recurrent projection L
arXiv:2610.36617 | part | static state rank allocation L
arXiv:2610.41508 | part | coordinated hybrid checkpoint eviction L
arXiv:2611.26153 | different | exact state migration and scheduling L
arXiv:2612.22039 | part | cross-request working-set scheduling L
arXiv:2612.16206 | different | prefix routing and eviction L
arXiv:2607.16892 | part | cross-request reservation under uncertain lengths L
arXiv:2607.16184 | different | dynamic weight precision L
rStation:kv_cache_pareto_frontier/1 | part | guided hybrid KV page precision L
rStation:kv_cache_pareto_frontier/4 | different | sparse reads, resident precision unchanged L
rStation:kv_cache_pareto_frontier/8 | part | fixed hybrid KV cost frontier L
rStation:kv_cache_pareto_frontier/9 | part | recurrent cost crossover and concurrency L
```