```text
VERDICT: GO — Whether delaying 3→2-bit conversion improves answer accuracy over an identical terminal allocation at equal peak memory remains unmeasured, size unknown. Measure that first. Progressive quantization itself is published.

DECISION SEQUENCE

1. Fix horizon N, protected prefix m and payload budget B=2N+m, in equal-sized block units.
2. Write new blocks at three bits while capacity permits.
3. Repeatedly demote the oldest eligible three-bit block until the cache fits.
4. At N, compare against writing the same terminal widths immediately.

The schedule implies min(t−m,2(N−t)) three-bit suffix blocks for t≥m. The final insertion requires demoting the incoming block too. Account for staging memory. Equal widths also leave potentially different reconstruction errors.

CLOSEST WORKS

[PM-KVQ](https://arxiv.org/pdf/2505.18610), May 2025, revised July 2026. §3.1: “Once the memory budget is fully utilized, we apply a bit-width shrinking strategy”. Appendix C.8 explicitly attributes benefits to earlier high-precision generation. Table 2, DeepSeek-Qwen-7B, batch 40, AIME24 pass@1: 40.00 versus KIVI 32.08. Uses 16→8→4→2 and transformer-layer allocation. Calibration also changes. This is not an isolated estimate of FIFO scheduling.

[DEFECT](https://arxiv.org/pdf/2612.22714), December 2026. Appendix, Cache Layout and Page Lifecycle: “the oldest complete page is quantized”. Protects 32 initial tokens and maintains 128 recent tokens. Table 8 shows GPQA 55.56→58.08 with those buffers, holding historical rate fixed. Its recent window stays fixed rather than shrinking with remaining capacity.

[Geodesia-KV](https://arxiv.org/pdf/2608.23599), August 2026. §3.2: “its assigned precision becomes immutable.” Protects sinks and recent pages, then uses attention-weighted rate–distortion allocation at retirement. Different selection rule and evaluation endpoint.

[Downshift](https://arxiv.org/pdf/2612.18060), December 2026. §3.4: “it demotes the requests that free the most blocks until the shortfall is covered.” Pressure-triggered physical reclamation across requests using nested codes.

[MultiAlloc](https://arxiv.org/pdf/2610.18642), October 2026. Appendix p.12: “inference directly applies the static policy without online profiling, search, or dynamic reallocation.” Table 1, Llama-3-8B, 423 MB average: 46.35 versus PM-KVQ 44.95.

LOCAL IDS

arXiv:2505.18610v2 | part | cap-triggered progressive shrinking, different allocation axis
arXiv:2505.18610 | part | original version of same method
arXiv:2612.22714 | part | protected prefix and FIFO conversion, fixed window
arXiv:2608.23599 | part | irreversible page demotion by estimated distortion
arXiv:2612.18060 | part | pressure-triggered request demotion
arXiv:2610.18642 | part | static budget allocation
arXiv:2603.08727 | part | importance-based demotion and eviction
arXiv:2508.04257 | part | sink protection, no capacity schedule
arXiv:2402.02750 | part | recent high-precision residual
arXiv:2611.29497 | part | utility-driven compression under cap
arXiv:2510.01290 | part | thought-dependent precision
arXiv:2608.05326 | part | reversible window demotion
arXiv:2609.33536 | part | temporary reduced execution fidelity
arXiv:2612.14202 | part | runtime format conversion infrastructure
arXiv:2605.08317 | part | rate–distortion allocation
arXiv:2605.06675 | part | static distortion-based allocation
arXiv:2612.16389 | part | streaming geometry-dependent precision
arXiv:2608.28911 | part | semantic precision selection
arXiv:2512.19206 | part | query-dependent precision selection
arXiv:2610.19605 | part | pair-dependent key precision
arXiv:2610.05685 | part | byte-matched decode comparison
rStation:kv_cache_pareto_frontier/1 | part | selective page upgrades from host copy
arXiv:2609.07966 | different | admission-time configuration
arXiv:2609.32663 | different | distance-based retention
arXiv:2605.23200 | different | attention-mass eviction quotas
arXiv:2607.16184 | different | changes expert weights

ACCESS

Local classifications beyond the five linked papers, ARKV, Allotrope and KVSink rely on supplied listings. KVSink PDF failed, HTML opened. [vLLM #49198](https://github.com/vllm-project/vllm/issues/49198), July 2026, proposes recency tiers without benchmark evidence.

NEED AND BASELINE

Long-reasoning users already benefit from exploiting early spare capacity. Compare directly against PM-KVQ, MultiAlloc, and the identical static prefix plan. Measure paired accuracy, actual peak bytes and decode latency. Separate early termination from horizon-reaching runs and isolate double quantization. A theory contribution must justify FIFO over competing demotion orders.
```