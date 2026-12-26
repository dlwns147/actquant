# Codex: GO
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

# Claude: STOP
```
VERDICT: STOP
The core of this method is already published. PM-KVQ stores the KV cache at higher precision, then shrinks the bit width when memory is full, so the cache ends at an allocated final width. What is left would not change what the person does.

Closest works
- PM-KVQ, arXiv 2505.18610 (May 2025; v2 July 2026; full HTML opened). §3.1 says "Once the memory budget is fully utilized, we apply a bit-width shrinking strategy", going "16, 8, 4, and 2 bits". The final widths per transformer block come from an integer program (§3.2). The first and most recent 128 tokens are kept at INT16 (§4.1.2). §C.8: "the first 16K tokens are generated using a higher-precision KV cache".
  - Shares: start wide, requantize under a cap, finish at the static plan's widths, protected prefix.
  - Differs: it starts at 16 bit, not 3. It does not say whether the oldest tokens are shrunk first. It has no ablation of progressive versus static at the same final widths (v2: Tables 4, 7 and 12 do not isolate it). The plan's 3-bit start spends less of the early slack, so on paper it is weaker than PM-KVQ.
- BreadthKV, arXiv 2610.05685 (Oct 2026; HTML opened). Tokens drop from fp16 to b bit as they age, but "b is fixed for the whole run". §5.2: "No single bit-width is best everywhere". It cites PM-KVQ for lowering precision over time and does not test that itself.
- Downshift, arXiv 2612.18060 (Dec 2026). Seen only on the file note and a secondary summary page; the arXiv page was not opened. It lowers the KV precision of requests already running, under memory pressure, by dropping low-order bits of a nested INT8 code.
- RateQuant, arXiv 2605.06675. Seen in a search snippet only. It lists recency-aware bits ("more bits to recent tokens") as future work.
- Listing only: ThinKV 2510.01290. Would not open (binary PDF): CoMiX KV 2611.10096.

Ids from the files
- 2505.18610 / 2505.18610v2 PM-KVQ: same. Decided by the shrink-when-full step.
- 2612.18060 Downshift: part. Requantizes under pressure, but per request and for latency.
- 2611.29497 Gossamer: part. Chooses quantization when the cap is exceeded, alongside eviction.
- 2603.08727 ARKV: part. Demotes to FP8 under a cap, by importance, not age.
- 2609.33536 ElasticKV: part. Changes fidelity under memory pressure.
- 2609.07966 MetaKV: different. Picks one configuration at admission.
- 2402.02750 KIVI: part. Age split (recent fp16), one fixed width.
- 2610.11245 READKV: different. The stored code is fixed; only what is read changes.
- 2511.18643 Kitty: part. Supports the protected first 32 tokens.
- 2508.04257 KVSink, 2403.01241 IntactKV: part. The protected-prefix step only.
- rStation/1, rStation/8, 2607.16184 PagedWeight, 2026.findings-acl.201 HqeKV: different. Static or per-page allocation.

Is the need real?
Yes. PM-KVQ (long chain-of-thought under a memory budget) and Downshift (serving under pressure) both meet it today by writing wide and shrinking when memory runs out.

What is still unmeasured
Nobody has measured the isolated gain over the static plan at equal memory. The size is unknown: the PM-KVQ 2-bit, batch-40 gap (40.00 vs 32.08 AIME-24 against KIVI, Table 2) mixes three components. The gain also shrinks as outputs get longer, because only the tokens read before the cap fills benefit (§C.8). That is a measurement of a published method, not a new one, so it does not meet the "novel" goal.

Baseline any plan must beat
PM-KVQ's progressive shrink (Equivalent Right Shift, 16→8→4→2 bits, sink and recent window at INT16). A plan must also beat the static plan with its slack filled at the highest width that fits.
```

Sources:
- [PM-KVQ](https://arxiv.org/html/2505.18610), [v2](https://arxiv.org/html/2505.18610v2)
- [BreadthKV](https://arxiv.org/html/2610.05685)
- [Downshift summary](https://welcome.ai/content/downshift-adaptive-memory-management-for-reliable-llm-serving)
- [RateQuant](https://arxiv.org/html/2605.06675)
- [ThinKV](https://arxiv.org/html/2510.01290)
- [CoMiX KV](https://arxiv.org/pdf/2611.10096)
- [ARKV](https://arxiv.org/html/2603.08727v1)

