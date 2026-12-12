## Literature survey through 2026-12-13

I checked ten additions to the map, including a December revision. The strongest direct long-output comparison I found is ThinKV’s against R-KV and PM-KVQ on dense reasoning models. For serving under memory pressure, ElasticKV reports zero preemptions on its highest-load ShareGPT replay, versus more than 1,000 for each exact-fidelity baseline. QEvict provides a useful counterexample to a general advantage for eviction plus quantization. At roughly 20% persistent KV memory on Llama-3.1-8B GSM8K, QEvict scored 79.09% and KIVI scored 79.98%, while the best eviction-only arm scored 31.16%. [ThinKV, §6 and Appendix E.11–E.12](https://arxiv.org/html/2510.01290) · [ElasticKV, §§4.2–4.4](https://arxiv.org/html/2609.33536#S4) · [QEvict, Table 8](https://arxiv.org/html/2608.05326#A4)

The closest hybrid evidence concerns reuse between requests. HiState jointly manages KV residency and recurrent checkpoints across GPU, CPU and SSD. SuffixReplay tests Qwen3.5-4B in BF16 and exposes both sides of the replay trade-off. At 16K, it cuts median TTFT by 66% when a branch falls 3–4K tokens beyond SGLang’s latest checkpoint. At 35K with eight synchronized sessions that can resume exactly at checkpoints, SGLang takes 121 ms and SuffixReplay takes 143–174 ms. I found no paired Suite v1 result for time-varying allocation of **both live KV and live recurrent-state precision** on fixed-W4 Qwen3.5-4B at equal measured runtime bytes. The measured hybrid gains below are for prefix reuse, checkpoint residency, or state reconstruction. [HiState, §§3–4](https://arxiv.org/html/2610.41508) · [SuffixReplay, §7](https://arxiv.org/html/2609.33477#S7)

The current vLLM design page describes a shared free-block queue and earlier eviction of superseded recurrent checkpoints. SGLang documents configurable checkpoint placement for Mamba, GDN and KDA. These establish the allocator and checkpoint policies available in the documented implementations. OpenReview’s browser challenge blocked verification of the new reversible-precision DynamicKV submission and HybridCache’s comparison tables. [vLLM hybrid cache manager](https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/) · [SGLang checkpoint documentation](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hybrid_cache_checkpoints.mdx) · [DynamicKV submission](https://openreview.net/forum?id=ReOTai8HD3) · [HybridCache publication page](https://www.microsoft.com/en-us/research/publication/hybridcache-enhancing-prefix-caching-for-linear-softmax-language-models/)

```searches
searches:
- {query: "December 2026 arXiv adaptive KV-cache residency, eviction, and dynamic compression", where: "arXiv", hits: ["arXiv:2612.16206 CoRE/APP", "arXiv:2611.40469 KVSeal", "arXiv:2610.22130v2 DropKV"], open: "The serving and retention gains use different endpoints. No joint live-state precision comparison."}
- {query: "Hybrid recurrent checkpoint offload, suffix replay, and position-independent caching", where: "arXiv / OpenReview / public implementation docs", hits: ["arXiv:2610.41508 HiState", "arXiv:2609.33477 SuffixReplay", "arXiv:2608.11231 LinearKV", "arXiv:2607.01299 Hypic", "OpenReview:ZlPah7doRw HybridCache"], open: "HybridCache comparison tables blocked. Other papers measure different reuse regimes and baseline configurations."}
- {query: "Dynamic KV precision under preemption, same-memory serving, and chunked-prefill reclamation", where: "arXiv / OpenReview", hits: ["arXiv:2609.33536 ElasticKV", "arXiv:2608.23658 Elastic KV Cache", "OpenReview:ReOTai8HD3 DynamicKV"], open: "ElasticKV's full paper adds evidence beyond the prior map query. DynamicKV's primary evaluation was inaccessible."}
- {query: "PM-KVQ progressive quantization versus mixed eviction plus quantization on long-output reasoning", where: "arXiv / ICLR proceedings", hits: ["arXiv:2608.05326 QEvict", "arXiv:2510.01290 ThinKV"], open: "No common packed-memory comparison across both papers. ThinKV contains a direct PM-KVQ comparison."}
refs:
- {id: "arXiv:2612.16206", title: "Coordinated KV Cache Residency and Adaptive Prefix Eviction for Agentic LLM Serving", url: "https://arxiv.org/html/2612.16206", checked: "2026-12-13"}
- {id: "arXiv:2610.22130v2", title: "DropKV: Decoupling Residual-Output Perturbation for Near-Optimal KV-Cache Eviction", url: "https://arxiv.org/html/2610.22130v2", checked: "2026-12-13"}
- {id: "arXiv:2611.40469", title: "KVSeal: Serving Long-Context LLMs with Losslessly Compressed KV Caches", url: "https://arxiv.org/html/2611.40469", checked: "2026-12-13"}
- {id: "arXiv:2610.41508", title: "HiState: Hierarchical Prefix Cache Management for Hybrid LLM Serving in Agentic Workloads", url: "https://arxiv.org/html/2610.41508", checked: "2026-12-13"}
- {id: "arXiv:2609.33536", title: "Does Execution Require Target KV Fidelity? A Mixed-Fidelity KV Runtime for LLM Serving", url: "https://arxiv.org/html/2609.33536", checked: "2026-12-13"}
- {id: "arXiv:2609.33477", title: "Just Let Linear States Forget the Distant Past: Prefix Caching via SuffixReplay for Hybrid LLMs", url: "https://arxiv.org/html/2609.33477", checked: "2026-12-13"}
- {id: "arXiv:2608.23658", title: "Elastic KV Cache for LLM Serving:A Working Reclamation Mechanism, and Why Chunked Prefill Already Closes the Gap", url: "https://arxiv.org/html/2608.23658", checked: "2026-12-13"}
- {id: "arXiv:2608.11231", title: "LinearKV: One Cached State Suffices for Position-Independent Caching in Hybrid LLMs", url: "https://arxiv.org/html/2608.11231", checked: "2026-12-13"}
- {id: "arXiv:2608.05326", title: "QEvict: Recoverable Quantized KV Eviction for Attention-Drift-Robust Long-Context Decoding", url: "https://arxiv.org/html/2608.05326", checked: "2026-12-13"}
- {id: "arXiv:2607.01299", title: "Hypic: Position-Independent Caching for Hybrid-Attention LLM Serving", url: "https://arxiv.org/html/2607.01299", checked: "2026-12-13"}
- {id: "arXiv:2510.01290", title: "ThinKV: Thought-Adaptive KV Cache Compression for Efficient Reasoning Models", url: "https://arxiv.org/html/2510.01290", checked: "2026-12-13"}
papers:
- id: "arXiv:2612.16206"
  title: "Coordinated KV Cache Residency and Adaptive Prefix Eviction for Agentic LLM Serving"
  date: "2026-12"
  result: "Table 1, with a 120 GB host tier: CoRE cuts mean TTFT from 24.73 to 15.31 s on Codex and 4.21 to 2.64 s on SWE-rebench. APP alone reaches 22.36 and 2.76 s. Combining them reaches 15.45 and 2.70 s."
  assumption: "§5.1: vLLM 0.30.0 plus Mooncake 0.3.14, Qwen3-30B-A3B-Instruct-2507, four Ascend 910B NPUs with 64 GB HBM each. CoRE makes KV in peer HBM reachable. APP adapts eviction to observed prefix reuse."
  endpoint: "Mean and p95 TTFT in seconds, plus prompt block hit fractions, on coding-agent traces."
  open: "§5.2 and Table 2: SWE-agent already hits on about 95% of blocks with the host tier. CoRE raises mean TTFT from 0.423 to 0.464 s. The allocation concerns reusable KV blocks."
  contradicts: ""
- id: "arXiv:2610.22130v2"
  title: "DropKV: Decoupling Residual-Output Perturbation for Near-Optimal KV-Cache Eviction"
  date: "2026-12"
  result: "Table 1: at 128K and a 5% KV retention budget, Llama-3.1-8B-Instruct averages 82.00 on RULER versus AnDPro 79.65, SnapKV 79.57 and FullKV 84.84."
  assumption: "§§4–5: ranks removals by estimated attention-output perturbation using eight observation queries. The near-optimality bound depends on low attention mass and a directional cone condition. Evaluation uses one A100-80GB."
  endpoint: "RULER score points at matched retention fraction. This is a December 1 revision of an October preprint."
  open: "Table 1: Llama FWE falls to 49.73 versus 54.86 for PyramidKV. The perturbation guarantee is local to its attention objective. Packed-byte and long-output comparisons against mixed-precision methods were unverified."
  contradicts: "The aggregate directly beats AnDPro, the strongest compressed arm in the cited Llama row. PyramidKV is stronger on FWE."
- id: "arXiv:2611.40469"
  title: "KVSeal: Serving Long-Context LLMs with Losslessly Compressed KV Caches"
  date: "2026-11"
  result: "§5.2/Figure 10: at the same per-GPU decode KV budget, Llama-3.1-8B capacity grows from about 108K to 137K tokens/request. Across four models the gain is 24.0–26.4%."
  assumption: "§§3.2–3.4: open pages are BF16. Completed pages are losslessly encoded if calibrated exponent escape records fit. At PP=4 and batch=4, models run on four RTX 4090s or four L40S GPUs."
  endpoint: "Maximum context tokens per request and median inter-token latency. Table 1 measures 532 GB/s decode on RTX 4090 versus 512 GB/s for ZipServ on the paper's kernel benchmark."
  open: "§5.1/Figure 9: synthetic 128K attention drops to 0.85× raw FA2 speed at 5% escapes. Capacity depends on pages fitting the calibrated escape allowance."
  contradicts: ""
- id: "arXiv:2610.41508"
  title: "HiState: Hierarchical Prefix Cache Management for Hybrid LLM Serving in Agentic Workloads"
  date: "2026-10"
  result: "§4.2/Figure 8: up to 5.73× and 5.44× lower p99 TTFT than vLLM-Marconi and SGLang-HiCache respectively on Weka and TraceLab."
  assumption: "§§3.2–3.3: a hit reads all matched KV but one checkpoint. Checkpoint spacing responds to estimated KV and state residence times, with a uniform-access approximation in the spacing derivation. Eviction handles intermediate states and terminal KV/state bundles. §4.1 uses Qwen3.5-9B, one 80 GB H100, about 45 GiB GPU cache, 96 GiB pinned CPU memory and 150 GiB disk."
  endpoint: "p95/p99 TTFT ratios on coding-agent replay. The offload-capable vLLM-Disk extension is a closer control for the value of checkpoint placement."
  open: "§4.2: p50 slightly regresses against vLLM-Disk on Weka. The headline vLLM-Marconi comparison includes extra storage tiers. No live recurrent-precision endpoint."
  contradicts: "The comparison with vLLM-Disk shows an incremental effect from checkpoint placement and eviction beyond offloading alone on the tested traces."
- id: "arXiv:2609.33536"
  title: "Does Execution Require Target KV Fidelity? A Mixed-Fidelity KV Runtime for LLM Serving"
  date: "2026-09"
  result: "§§4.3–4.4: at the highest synthetic concurrency, 1.17–1.23× Exact-offload throughput and 2.0–2.6× lower mean TTFT. At the highest ShareGPT arrival rate, zero preemptions versus more than 1,000 for each baseline on each model, with 2.6% and 3.6% BASE exposure."
  assumption: "§§3.2–4.1: vLLM 0.15.0, demand-triggered demotion to executable high-byte BASE and asynchronous restoration from CPU. Main tests use an A100-80GB and Llama-3.1-8B-Instruct/Qwen3-8B. Host budget is matched to Exact-offload."
  endpoint: "Throughput ratios, TTFT, preemptions out of 5,000 ShareGPT requests, and 21-task LongBench score."
  open: "Table 1: Qwen3-8B scores 49.59 at the 5% BASE exposure cap, 49.42 at 20%, and 47.87 all-BASE. Synthetic serving uses 1,024 output tokens. No MATH cap-rate or 8–16K output accuracy under pressure. The map had the abstract-era query."
  contradicts: "Exact-offload is directly weaker under the tested load, even with the same host budget."
- id: "arXiv:2609.33477"
  title: "Just Let Linear States Forget the Distant Past: Prefix Caching via SuffixReplay for Hybrid LLMs"
  date: "2026-09"
  result: "Table 3: Qwen3.5-4B at 128 replay tokens retains 97.9% of full-prefill NarrativeQA score at 32K, 100% on RULER NIAH at 16K and 94.8% on GovReport at 32K. §7.3/Figure 9 reports 66% lower median TTFT at 16K when the continuation is 3–4K past SGLang's checkpoint."
  assumption: "§§4, 7.1: sparse group-entry anchors support replay through recurrent layers only. Qwen3.5-4B uses BF16, a single H800-80GB and the same SGLang scheduler/KV design, with default 8,192-token prefill chunks."
  endpoint: "Paired task-score ratios and serving TTFT in ms. At eight in-flight sessions and off-grid branches, the shorter 2,048-token SGLang checkpoint grid still trails by 1.5–2×."
  open: "§7.3/Figure 11: at 35K with eight synchronized sessions and aligned checkpoints, SGLang reaches 121 ms versus 143–174 ms for replay. Varied output lengths remove that gap. Evidence concerns resumed prefixes."
  contradicts: "The necessity of stored full checkpoints for page-level prefix reuse is challenged by bounded replay. Aligned SGLang checkpoints win in the synchronized control."
- id: "arXiv:2608.23658"
  title: "Elastic KV Cache for LLM Serving:A Working Reclamation Mechanism, and Why Chunked Prefill Already Closes the Gap"
  date: "2026-08"
  result: "§§4–5/Table 1: elastic reclamation reaches 364K KV tokens at 4.90 s median foreground TTFT; static 32K chunks reach 314K at 4.91 s; static 8K chunks reach 375K at 4.97 s. A static 3 GiB loan OOMs on a 62K-token prefill burst, which dynamic reclamation survives."
  assumption: "Single A100-40GB, Qwen2.5-7B-Instruct, vLLM 0.23.0. The scheduler lends activation reserve to decode and reclaims it before large prefill."
  endpoint: "KV capacity in tokens, TTFT in seconds, and prefill survival."
  open: "§§5, 8: the tested small chunks barely change median TTFT and recover more capacity. The work does not evaluate changing the numerical fidelity of execution-ready pages."
  contradicts: "Directly challenges the premise that a large prefill chunk is needed for competitive TTFT in this setup. It tests a different mechanism from mixed-fidelity ElasticKV."
- id: "arXiv:2608.11231"
  title: "LinearKV: One Cached State Suffices for Position-Independent Caching in Hybrid LLMs"
  date: "2026-08"
  result: "Tables 1 and 3: on Granite-4.0-H-Tiny with EPIC and 20% recompute, last-block initialization reaches 0.270 LongBench QA F1 versus 0.145 with exact chunk-state composition and 0.311 with full recompute. At 32K, median TTFT is 377 versus 429 ms for the two EPIC arms."
  assumption: "§4 holds the selector and recomputed positions fixed. One cached final-block state initializes sparse repair. Evidence spans one Mamba-2 model and two GDN models."
  endpoint: "Average QA token-F1, RULER scores and TTFT in ms at matched recomputation fraction."
  open: "Table 1: on Qwen3.6-27B with EPIC, last-block trails exact composition 0.468 to 0.473. The §4.4 seam ablation isolates initialization and omits other Hypic pipeline stages."
  contradicts: "Challenges the value of exact composition on Granite at fixed repair budget. In the Hypic-style seam ablation, Granite improves from 47.6% to 67.8% of full-recompute quality with last-block initialization."
- id: "arXiv:2608.05326"
  title: "QEvict: Recoverable Quantized KV Eviction for Attention-Drift-Robust Long-Context Decoding"
  date: "2026-08"
  result: "Appendix Table 8: on Llama-3.1-8B GSM8K at 20% persistent KV bytes, QEvict scores 79.09% versus Layer-DefensiveKV 31.16%, KIVI 79.98% at about 20%, and ZipCache 84.46% at about 22%."
  assumption: "§4 and Appendix B: dynamically routes historical windows among full precision, recoverable INT2 and eviction, with sink/recent regions protected. GSM8K is greedy and reserves 25% of the target cache for recent tokens."
  endpoint: "Exact-match accuracy at relative persistent KV bytes. Table 4 separately measures peak GPU GB and tok/s at batch 32 with 256 prompt and 1,024 generated tokens."
  open: "§5/Table 4: with FlashAttention-2, QEvict cuts peak GPU memory from 29.54 to 20.78 GB and drops throughput from 535.11 to 218.05 tok/s. Reconstruction and routing materialize temporary data. No PM-KVQ or ThinKV head-to-head was verified."
  contradicts: "Directly beats the tested eviction-only methods on this GSM8K row. KIVI is slightly ahead at approximately matched bytes."
- id: "arXiv:2607.01299"
  title: "Hypic: Position-Independent Caching for Hybrid-Attention LLM Serving"
  date: "2026-07"
  result: "§6/Figures 10–11: average TTFT reduction of 3.25× versus prefix caching and 1.66× sustainable QPS at a 1 s TTFT SLO. Warm-segment quality averages 1.71 points below full recompute across 16 model/task cells."
  assumption: "§§4–6: caches per-segment recurrent transition operators and zero-initialized states, composes them, and repairs attention around segment seams. Explicit segment markers, SGLang implementation and an eight-H20-3e node."
  endpoint: "Median TTFT, sustainable QPS, and task-score points on four hybrid models and five workloads. Source availability is stated in §1."
  open: "§6.2: the Ring models lose 3.44 and 3.29 points. The proposed routing-sensitivity explanation is observational. The comparison with LinearKV varies the initializer under a shared seam selector."
  contradicts: "Naive addition without transition operators loses 66.9% of full-recompute score in Hypic's experiment. LinearKV's single-state initializer is a distinct and stronger comparator on Granite."
- id: "arXiv:2510.01290"
  title: "ThinKV: Thought-Adaptive KV Cache Compression for Efficient Reasoning Models"
  date: "2025-10"
  result: "§6/Table 2: R1-Llama-8B at 32K generation and a 1,024-token cache budget reaches 8,412 tok/s at 2.51% of FullKV footprint versus overlapped R-KV's 2,321 tok/s at 5.48% on A100, using each arm's maximum batch. In the vLLM comparison at batch 256, Appendix Table 12 reports 6,622 versus 4,883 tok/s at the same token budget."
  assumption: "§§3–5: classifies thoughts online, assigns mixed precision by thought type, and progressively evicts entries. Continuous Thinking reuses evicted slots to avoid gather compaction."
  endpoint: "Generated tokens/s, relative KV footprint, and task accuracy. Appendix Table 13 gives Qwen3-8B LiveCodeBench 53.4% at 1,024 tokens, 55.2% at 2,048, and FullKV thinking 55.6%."
  open: "Appendix Table 8: on MobileLLM-R1-950M GSM8K, 24× compression scores 60.1% versus FullKV 67.5%. Maximum-batch throughput combines compression and batching. No joint recurrent-state allocation was tested."
  contradicts: "Appendix E.11 compares with PM-KVQ and R-KV on accuracy versus footprint. ThinKV reports most of its operating points ahead at equivalent or smaller footprint. This is the authors' comparison on their evaluated workloads."
```