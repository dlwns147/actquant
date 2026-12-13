I found 11 papers with evidence relevant to the allocation search, ordered by first public posting. Gossamer provides the closest new comparison on long-output reasoning. Its accuracy results use a cache-entry budget with separate full-precision and quantized shares, and its accelerator throughput comes from a hardware model. KV-COBRA provides the clearest counterexample for a sensitivity proxy. Exact dynamic programming reduced the objective it optimized by 12–16% while worsening perplexity by about 0.5. [Gossamer, §§V-A–B](https://arxiv.org/html/2611.29497v1) · [KV-COBRA, §7 and Appendix D](https://arxiv.org/html/2609.24298v1)

The recurrent-state search mostly returned work already named in the map or its search history. I found no additional verified comparison that changes both live recurrent-state precision and KV compression during a single long generation under one measured device-memory cap with fixed W4 weights. The supplied map shows 40 of 94 entries, so novelty is relative to the visible IDs and dated search notes. Code availability below means a repository was located or linked by the paper. Execution and reproduction were outside this read-only pass.

```searches
searches:
- {query: "KV cache budget long reasoning adaptive quantization eviction December 2026; after:2026-12-10 before:2026-12-15", where: "arXiv / web", hits: ["arXiv:2612.16206 Coordinated KV Cache Residency and Adaptive Prefix Eviction for Agentic LLM Serving", "arXiv:2611.29497 Gossamer"], open: "The December hit prices reusable prompt blocks and measures TTFT. Gossamer prices a live KV cache but leaves a matched measured-GPU-memory comparison open."}
- {query: "KV cache long reasoning output adaptive compression mixed precision 2026 arxiv", where: "arXiv / ICLR", hits: ["arXiv:2610.37921 FAD-KV", "arXiv:2605.23200 Adaptive Mass-Segmented KV Compression"], open: "Dictionary size and retained-token quotas are distinct accounting units. Neither comparison establishes a measured byte-matched win over progressive KV quantization."}
- {query: "KV cache joint pruning quantization budget OpenReview 2026; RDKV Rate-Distortion Bit Allocation Joint Eviction Quantization; KV-COBRA NeurIPS 2026 bit rank", where: "OpenReview discovery / arXiv primary texts / NeurIPS", hits: ["arXiv:2609.37988 KV-Kaizen", "arXiv:2609.24298 KV-COBRA", "arXiv:2605.08317 RDKV"], open: "The matched budgets concern trained configurations, key/value bit splits, or compression once after prefill. They do not establish how to reallocate a live hybrid cache as output grows."}
- {query: "KV cache quantization mixed precision knapsack budget adaptive decoding 2026; MetaKV adaptive compression peak memory; RateQuant", where: "arXiv / AAAI discovery", hits: ["arXiv:2609.07966 MetaKV", "arXiv:2605.06675 RateQuant"], open: "Prompt-level configuration choice and static head sensitivity leave within-generation switching and long-output answer prediction unverified."}
- {query: "Geodesia-KV monotone precision demotion; KVSculpt adaptive budget allocation; ARKV CCGRID adaptive reasoning KV quantize evict", where: "arXiv / IEEE CCGrid / GitHub", hits: ["arXiv:2608.23599 Geodesia-KV", "arXiv:2603.27819 KVSculpt", "arXiv:2603.08727 ARKV"], open: "Located public Geodesia-KV and ARKV repositories. The controlled quality comparisons range from perplexity to short reasoning and do not establish long-output matched-memory accuracy."}
- {query: "Qwen3.5 Gated DeltaNet recurrent state quantization; hybrid recurrent-state KV memory budget; state precision allocation 2026", where: "arXiv / web / local map deduplication", hits: [], open: "The strongest state-specific hits were already named by ID or title in the map or dated search notes. No additional verified dynamic KV plus live recurrent-state result entered the paper list."}
refs:
- {id: "arXiv:2612.16206", title: "Coordinated KV Cache Residency and Adaptive Prefix Eviction for Agentic LLM Serving", url: "https://arxiv.org/html/2612.16206v1", checked: "2026-12-14"}
- {id: "arXiv:2611.29497", title: "Gossamer: A Utility-Driven Architecture for Constant-Budget KV Cache Compression in Reasoning LLMs", url: "https://arxiv.org/html/2611.29497v1", checked: "2026-12-14"}
- {id: "arXiv:2610.37921", title: "FAD-KV: Adaptive Dictionary KV Caching for Efficient Reasoning Decoding", url: "https://arxiv.org/html/2610.37921v1", checked: "2026-12-14"}
- {id: "arXiv:2609.37988", title: "KV-Kaizen: Learning Context-Adaptive Cache Compression Choices", url: "https://arxiv.org/html/2609.37988v1", checked: "2026-12-14"}
- {id: "arXiv:2609.24298", title: "KV-COBRA: KV Cache Compression via Co-Optimized Bit-Rank Allocation", url: "https://arxiv.org/html/2609.24298v1", checked: "2026-12-14"}
- {id: "arXiv:2609.07966", title: "MetaKV: Adaptive KV Cache Compression for Constrained LLM Inference", url: "https://arxiv.org/html/2609.07966v1", checked: "2026-12-14"}
- {id: "arXiv:2608.23599", title: "Squeezing the Cache, Preserving the Truth: Monotonic Equipotential Allocation with Geodesia-KV", url: "https://arxiv.org/html/2608.23599v1", checked: "2026-12-14"}
- {id: "arXiv:2605.23200", title: "Adaptive Mass-Segmented KV Compression for Long-Form Reasoning", url: "https://arxiv.org/html/2605.23200v1", checked: "2026-12-14"}
- {id: "arXiv:2605.08317", title: "RDKV: Rate-Distortion Bit Allocation for Joint Eviction and Quantization of the KV Cache", url: "https://arxiv.org/html/2605.08317v1", checked: "2026-12-14"}
- {id: "arXiv:2605.06675", title: "RateQuant: Optimal Mixed-Precision KV Cache Quantization via Rate-Distortion Theory", url: "https://arxiv.org/html/2605.06675v1", checked: "2026-12-14"}
- {id: "arXiv:2603.08727", title: "ARKV: Adaptive and Resource-Efficient KV Cache Management under Limited Memory Budget for Long-Context Inference in LLMs", url: "https://arxiv.org/html/2603.08727v1", checked: "2026-12-14"}
papers:
- id: "arXiv:2612.16206"
  title: "Coordinated KV Cache Residency and Adaptive Prefix Eviction for Agentic LLM Serving"
  date: "2026-12"
  result: "With a 120 GB Mooncake host tier, CoRE reduced mean TTFT by 29.3–38.1% on three workloads but raised it by 9.7% on the fourth. Adding APP slightly worsened mean TTFT relative to CoRE alone on all four Table 1 traces."
  assumption: "CoRE routes requests using peer prefix residency. APP allocates reusable prefix blocks across sessions. Setup uses Qwen3-30B-A3B-Instruct on four Ascend 910B NPUs and 128-token blocks."
  endpoint: "Mean and p95 TTFT in seconds on four coding traces, §5.1 and Table 1."
  open: "§6 leaves eviction across separate engine HBM pools open. This is evidence about prefix residency across requests. Active-generation precision and answer quality were outside the evaluation."
  contradicts: "No direct contradiction. The CoRE+APP rows show that prefix routing and smarter eviction do not necessarily improve TTFT when combined."
- id: "arXiv:2611.29497"
  title: "Gossamer: A Utility-Driven Architecture for Constant-Budget KV Cache Compression in Reasoning LLMs"
  date: "2026-11"
  result: "QwQ-32B scored 55.0% on MATH-500 at reported budget 256, nearly twice R-KV according to §V and Fig. 16. On DeepSeek-Llama-8B LongBench v2, Gossamer scored 30.4% versus Cake 29.2% and FullKV 30.8% at reported budget 2,048."
  assumption: "When the cache exceeds its cap, the controller compares eviction, merging and quantization utilities. The accuracy setup specifies 75% full-precision and 25% quantized entries. Main reasoning caps are 8,192 output tokens for MATH-500 and 16,384 for AIME 2024."
  endpoint: "Stochastic pass@1 and cache-entry budget, §§IV-E and V-A, Table I and Fig. 16. Accelerator performance uses modeled HBM2 and a synthesized 28 nm design, §V-B."
  open: "At budget 1,024 on DeepSeek-Llama-8B MATH-500, 87.6% of actions were evictions and 2.3% were merges. Those frequencies do not identify how much accuracy each action contributed. An exact Fig. 16 R-KV value and a byte-matched packed-GPU result were not verified."
  contradicts: "No direct contradiction. R-KV and SnapKV lose in the reported low-budget accuracy setting. Oaken and Ecco are throughput comparators in the architecture study."
- id: "arXiv:2610.37921"
  title: "FAD-KV: Adaptive Dictionary KV Caching for Efficient Reasoning Decoding"
  date: "2026-10"
  result: "On Llama-3.1-8B-Instruct, fixed-size FAD-KV GM scored 65.0% LongReason versus fixed Lexico 61.0% and append-style GM 66.0%. On Llama-3.2-3B-Instruct GSM8K, fixed GM scored 22.0% versus Lexico 28.4%."
  assumption: "Screen a candidate atom pool, sparsely encode incoming KV vectors and replace inactive atoms to keep dictionary size fixed. The per-token sparse codes still consume space."
  endpoint: "Reasoning accuracy in percent in §§5.1–5.2 and Table 1. §5.3 separately evaluates selected RULER tasks at 8K and 16K."
  open: "The fixed-dictionary policy sometimes gives up the benefit of append-style growth. The comparison fixes dictionary capacity and does not report a generation-length-independent cap on total KV storage."
  contradicts: "No direct contradiction. Append-style GM and PL are stronger on some Table 1 cells when dictionary growth is allowed."
- id: "arXiv:2609.37988"
  title: "KV-Kaizen: Learning Context-Adaptive Cache Compression Choices"
  date: "2026-09"
  result: "On Qwen2.5-7B, trained precision plus depth scored 0.679 mean IFEval/GSM8K accuracy at nominal 4× compression, equal to the uncompressed SFT control. Post-hoc KIVI g128 scored 0.680 at 3.21× and 0.652 at 5.15×."
  assumption: "Fine-tuning learns a context-conditioned per-layer selector over available precision, rank and depth choices. Compression targets enter training. Configurations using rank have a separate MLA control."
  endpoint: "Mean task accuracy on a zero-to-one scale and cache reduction versus BF16, §3, Appendix F Tables 10 and 18. The appendix distinguishes nominal factors from factors that include metadata."
  open: "Wider target sets can overshoot the requested compression even when every target is reachable, Appendix F.6. The evidence relies on fine-tuning and does not establish a live schedule on a fixed production checkpoint."
  contradicts: "No direct contradiction. The KIVI sweep brackets the trained result at different cache sizes. It is not a byte-identical head-to-head win."
- id: "arXiv:2609.24298"
  title: "KV-COBRA: KV Cache Compression via Co-Optimized Bit-Rank Allocation"
  date: "2026-09"
  result: "At a nominal 3+4 K/V bits-per-dimension split on Llama-3.1-8B, the KL variant scored 6.52 WikiText-2 PPL versus KQ-SVD 6.83 and FP16 5.71. In the same split, the MSE variant scored 13.59 LongBench F1 versus KL 12.35, KQ-SVD 11.55 and FP16 15.80."
  assumption: "Allocate key bits and rank across layers, heads and channels in a calibrated rotated basis. The joint K/V sweep uses uniform per-head value compression."
  endpoint: "WikiText-2 perplexity and mean F1 over five LongBench tasks, 50 samples per task, Tables 4–5. Table 1 accounts for scheme-specific metadata separately."
  open: "Exact DP reduced summed surrogate distortion 12–16% while raising PPL about 0.5 on average, §7 and Appendix D. The better variant also changes between PPL and F1 in the same split. Long-output answer ranking remains unverified."
  contradicts: "The same-codec DP ablation contradicts the claim that a lower value of this summed distortion objective guarantees better PPL. KQ-SVD is stronger in some other split cells."
- id: "arXiv:2609.07966"
  title: "MetaKV: Adaptive KV Cache Compression for Constrained LLM Inference"
  date: "2026-09"
  result: "At the 30 MB peak-KV threshold, the fraction of prompts answered correctly within both limits improved by 0.10–0.13 over the configuration selected statically for each budget pair. At 80 MB and 50 s the gain fell to about 0.01."
  assumption: "LightGBM predicts latency, peak KV memory and correctness for ten whole-prompt configurations from FullKV, KVQuant, H2O and RocketKV. One configuration is chosen at admission."
  endpoint: "Constrained success rate on 1,232 held-out prompts across four datasets, using Llama-3.1-8B on one RTX PRO 6000 Blackwell Server Edition, §3.1, Fig. 2 and Table 2."
  open: "The budget filter uses predicted resource use, and §3 reports violations. No within-generation reselection or transfer to an unseen hardware/model pair was verified."
  contradicts: "No direct contradiction. The strongest static configuration changes with the budget, and static H2O 60% closes most of the gap at the loose limit."
- id: "arXiv:2608.23599"
  title: "Squeezing the Cache, Preserving the Truth: Monotonic Equipotential Allocation with Geodesia-KV"
  date: "2026-08"
  result: "Across 11 PG-19 books, graded+RD scored 15.490 PPL at 4.989 resident bits/value versus KIVI-4 at 15.475 PPL and 5.031 bits/value. The paired 95% interval included equality."
  assumption: "Causal attention mass and value distortion drive one-way precision demotion of 64-token pages."
  endpoint: "Incremental next-token PPL and resident bits/value, Table 3 and §5.3. The paper separately reports a 32K-context AWQ serving run in §6."
  open: "§§2 and 5.3 acknowledge missing retrieval/task validation and an unresolved KIVI-4 difference. Public repository located at https://github.com/geodesia-ai/geodesia-kv. Serving claims were checked in the paper only."
  contradicts: "The full PG-19 result does not support either policy's superiority near five resident bits/value. KIVI-4 is numerically ahead at slightly higher capacity."
- id: "arXiv:2605.23200"
  title: "Adaptive Mass-Segmented KV Compression for Long-Form Reasoning"
  date: "2026-05"
  result: "On DeepSeek-R1-Distill-Qwen-7B at 256 retained positions per layer, AMS-Expected scored 48.60% Math500 pass@1 versus AdaKV-ExpE2 32.60%, R-KV 37.20% and FullKV 52.80%. Plugging AMS into TriAttention improved it by up to 6.4 points in the reported comparisons."
  assumption: "Partition the decode cache by cumulative attention mass and reserve quotas for segments. The underlying token scorer can be swapped."
  endpoint: "Math500 and AIME pass@1 in percent at 256, 512 and 1,024 retained positions per layer, §4.2, Tables 1 and 5."
  open: "Appendix A flags dependence on batching, gather/compact implementation and the serving backend. The reported token quotas do not establish a measured-byte comparison with low-bit KV."
  contradicts: "No direct contradiction. The paired comparisons show that the same expected-attention or TriAttention scorer can yield better results with segment quotas."
- id: "arXiv:2605.08317"
  title: "RDKV: Rate-Distortion Bit Allocation for Joint Eviction and Quantization of the KV Cache"
  date: "2026-05"
  result: "On 16 LongBench tasks with Llama-3.1-8B-Instruct, RDKV scored 49.47 at 1,024L, 0.35 points below FullKV. At 64L it led the strongest evaluated baseline by 2.7 points."
  assumption: "Use prefill observation-window importance and calibrated distortion tables to assign token or channel widths, including zero-bit eviction, under one KV cap."
  endpoint: "LongBench macro score in points across the paper's normalized cache budgets from 64L to 1,024L, §4 and Table 1. Comparators include eviction, channel pruning and SnapKV plus ZipCache."
  open: "Appendix K explicitly freezes allocation after prefill. It leaves changes in attention during generation and matched-runtime-memory long-output performance open."
  contradicts: "No direct contradiction. The tight-budget result favors integrated width selection over the evaluated composition of SnapKV and ZipCache in this prefill-dominated setup."
- id: "arXiv:2605.06675"
  title: "RateQuant: Optimal Mixed-Precision KV Cache Quantization via Rate-Distortion Theory"
  date: "2026-05"
  result: "With TurboQuant on Qwen3-8B at 4.0 average bits, gradient-based allocation improved WikiText-2 PPL by 0.27 ± 0.06 over uniform allocation across three seeds, recovering 66% of the reported quantization loss."
  assumption: "Fit distortion curves for the base quantizer and use gradient sensitivity for a static per-head allocation. Comparisons hold base codec and total nominal bits fixed."
  endpoint: "WikiText-2 perplexity, §§4.1–4.4 and Table 2. PM-KVQ and KVTuner appear in the method taxonomy, while Table 2 compares against uniform TurboQuant."
  open: "Appendix M flags backward-pass calibration, head coupling, missing long-context validation and constant widths over token positions. At the 3-bit per-head floor the allocator has no room to differentiate."
  contradicts: "No direct contradiction. The result is a codec-matched improvement over uniform widths. A comparison against PM-KVQ on long-output reasoning was not verified."
- id: "arXiv:2603.08727"
  title: "ARKV: Adaptive and Resource-Efficient KV Cache Management under Limited Memory Budget for Long-Context Inference in LLMs"
  date: "2026-03"
  result: "The paper reports roughly 97% of full-cache LongBench score with a 4× reduction in KV footprint and up to 86% of baseline throughput on the evaluated Llama3/Qwen3 models."
  assumption: "Online token importance and layer sensitivity govern three actions under a cap: preserve BF16, demote to FP8 or evict. The recent window is protected."
  endpoint: "Relative LongBench quality, KV footprint ratio and generated tokens/s, §§IV–V. The compressed controls use BF16-only or FP8-only heavy hitters under a cap."
  open: "The setup leaves matched measured device memory against modern low-bit codecs and 8–16K natural-output reasoning unverified. Public implementation located at https://github.com/Large-scale-Sustainable-Computing-LSC/ARKV."
  contradicts: "No direct contradiction. The comparison supports mixing precisions against its restricted single-precision controls."
```