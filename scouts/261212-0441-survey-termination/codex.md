**Area 4 has direct evidence.** Recurrent-state rounding can lengthen reasoning, increase cap hits, and produce exact repetition loops. On Qwen3.5-9B, changing only recurrent-state storage from FP32 to bf16 round-to-nearest raised 32K cap hits from **118 to 223 of 590**. When affected items were sampled again at 128K, 93 bf16 runs and 44 FP32 runs still failed to finish. On Nemotron-Nano-9B-v2, 30 of 31 additional bf16 cap-hit items finished on rerun. The same 32K endpoint therefore captures different behavior across models. These were fresh reruns, so they establish whether an *item* can finish under a larger budget. [Lost in Rounding, §5, Table 2](https://arxiv.org/html/2611.12127)

**The remaining hybrid-model gap is joint allocation at deployment cost.** ReplaySSM already shows that changing which state copy feeds the next update can recover accuracy at low read precision. Its long-output tests use roughly 1K-token prompts, and its 130K-input tests generate 18–81 tokens with thinking disabled. I found no comparison that jointly allocates attention KV and recurrent-state precision with fixed quantized weights, matches measured runtime memory, and separates delayed completion from persistent loops on workloads with both long input and long output. [ReplaySSM, Appendix E, Tables 12–13](https://arxiv.org/html/2610.13778)

The search through **2026-12-12** yielded ten additions to the supplied map and two previously mapped papers retained as comparison anchors. The numbers below are reported results. Cache-token budgets, persistent rows, KV memory-time, and total runtime memory are identified separately because they support different comparisons.

```searches
searches:
- {query: "after:2026-12-08 before:2026-12-13 KV cache compression reasoning termination recurrent quantization arxiv; December 1–12 follow-up with repetition, non-termination, length inflation, or cap rate", where: "web search of arXiv and OpenReview", hits: [], open: "No additional December paper with a verified KV- or state-specific termination comparison surfaced."}
- {query: "arXiv KV cache compression long reasoning repetitive loops overthinking token eviction reasoning length; early exit reasoning KV cache compression stop thinking eviction", where: "arXiv and OpenReview", hits: ["2611.25433 RoCoKV", "2610.20641 AbridgeKV", "2609.04971 BeaconKV", "2608.15797 KV-Rescue", "2512.12008 Hold Onto That Thought", "2512.07993 SkipKV", "2510.08525 Which Heads Matter for Reasoning?"], open: "These results cover eviction, learned cache representations, head assignment, and candidate termination. Only some report cap hits."}
- {query: "KV cache quantization long output reasoning trace length nontermination cache precision 2-bit loop KV-only before:2026-12-13", where: "arXiv, followed to byte-matched and extended-cap comparisons", hits: ["2610.05685 Spend Bytes on Breadth"], open: "The byte-matched intervention changes both precision and the number of retained tokens."}
- {query: "recurrent state quantization hybrid reasoning output length stochastic rounding Qwen3.5 long generation rounding AIME; ReplaySSM reasoning length capped hybrid replay state", where: "arXiv, followed through the comparison passages in Lost in Rounding", hits: ["2611.12127 Lost in Rounding", "2610.13778 ReplaySSM", "2609.39185 Low-Discrepancy Dither"], open: "The papers measure different endpoints: free-running completion, checkpoint feedback, and divergence on matched prefixes."}
- {query: "quantization reasoning predict failure calibration loop repetition quantized model metric short rollout cap rate", where: "arXiv", hits: ["2607.11317 Calibrated e-CUSUM Decoding"], open: "The reported detector labels failing traces during decoding. Its calibration and evaluation lack a strict disjoint split."}
- {query: "site:openreview.net OR site:github.com KV-Rescue SkipKV reasoning repetition early termination release", where: "OpenReview and author code releases", hits: ["2512.07993 SkipKV"], open: "The SkipKV release provides model-specific length curves and a token-selection example. The example cannot establish a population loop rate."}

refs:
- {id: "arXiv:2611.25433", title: &roco "RoCoKV: Accelerating LLM Inference Serving through Uncertainty and Redundancy Aware KV Cache Compression", url: "https://arxiv.org/html/2611.25433", checked: "2026-12-12"}
- {id: "arXiv:2611.12127", title: &lost "Lost in Rounding: bf16 Recurrent State Makes Hybrid Reasoning Models Think Longer", url: "https://arxiv.org/html/2611.12127", checked: "2026-12-12"}
- {id: "arXiv:2610.20641", title: &abridge "AbridgeKV: Compressing Long Reasoning into the KV Cache of Learned Pause Tokens", url: "https://arxiv.org/html/2610.20641", checked: "2026-12-12"}
- {id: "arXiv:2610.13778", title: &replay "ReplaySSM: Cache SSM Inputs, Not State", url: "https://arxiv.org/html/2610.13778", checked: "2026-12-12"}
- {id: "arXiv:2610.05685", title: &breadth "Spend Bytes on Breadth: Precision-Count Trade-offs for Decode-Time KV Compression in Long Chain-of-Thought Reasoning", url: "https://arxiv.org/html/2610.05685", checked: "2026-12-12"}
- {id: "arXiv:2609.39185", title: &dither "Low-Discrepancy Dither for Quantized Recurrent State Caches", url: "https://arxiv.org/html/2609.39185", checked: "2026-12-12"}
- {id: "arXiv:2609.04971", title: &beacon "BeaconKV: Key-Value Cache Compression Guided by Beacon Queries for Efficient Large Reasoning Model Inference", url: "https://arxiv.org/html/2609.04971", checked: "2026-12-12"}
- {id: "arXiv:2608.15797", title: &rescue "KV-Rescue: Recovering Reasoning Language Model KV Eviction Loss via Stepwise Interleaving", url: "https://arxiv.org/html/2608.15797", checked: "2026-12-12"}
- {id: "arXiv:2607.11317", title: &cusum "Calibrated e-CUSUM Decoding for Quantized Reasoning Models: Why Token Log-Probability Is the Wrong Observable for Decoding Monitors", url: "https://arxiv.org/html/2607.11317", checked: "2026-12-12"}
- {id: "arXiv:2512.12008", title: &hold "Hold Onto That Thought: Assessing KV Cache Compression On Reasoning", url: "https://arxiv.org/html/2512.12008", checked: "2026-12-12"}
- {id: "arXiv:2512.07993", title: &skip "SkipKV: Selective Skipping of KV Generation and Storage for Efficient Inference with Large Reasoning Models", url: "https://arxiv.org/html/2512.07993", checked: "2026-12-12"}
- {id: "arXiv:2510.08525", title: &rlkv "Which Heads Matter for Reasoning? RL-Guided KV Cache Compression", url: "https://arxiv.org/html/2510.08525", checked: "2026-12-12"}

papers:
- id: "arXiv:2611.25433"
  title: *roco
  date: "2026-11"
  result: "RoCoKV varies pruning with uncertainty and scores redundancy. On R1-Qwen-7B MATH500 at a 128-token budget, reversing the pruning decision drops pass@1 from 80.0% to 5.8%. On R1-Llama-8B AIME25, throughput is 341.3 versus 247.3 tokens/s for full KV and 276.9 for R-KV."
  assumption: "The serving comparison uses vLLM, an A40, batch 16, and a 512-token cache budget. The accuracy ablation uses a different budget."
  endpoint: "Pass@1, tokens/s, and end-to-end seconds. §§3.2–3.4, Tables 1–2."
  open: "The reversal shows that pruning direction matters. The experiment does not measure how far in advance uncertainty identifies a persistent loop."
  contradicts: "Reports higher accuracy than SkipKV under tight budgets in §3.2. Its serving comparison does not test SkipKV's length result."

- id: "arXiv:2611.12127"
  title: *lost
  date: "2026-11"
  status: "Previously mapped comparison anchor"
  result: "On Qwen3.5-9B, bf16 round-to-nearest yields 1.265× paired geometric-mean output length and 70.8% accuracy versus 85.6% with FP32 state. Of the bf16 runs still unfinished at 128K, 85% are exact loops. Same-width stochastic rounding removes length inflation in four of five affected models."
  assumption: "The state write is changed in the decode kernel. Math evaluation covers 590 items. All items capped in either arm are eligible for fresh 128K reruns."
  endpoint: "Paired length ratio, cap count, exact repetition among unfinished runs, and answer accuracy. §§3–6, Tables 1–3."
  open: "Falcon-H1R-7B has no detectable length effect. Selective head protection transfers unevenly across model families. Attention-KV allocation is held outside the intervention."
  contradicts: "The same-width recovery weighs against a resolution-only account of bf16 failure. Nemotron and Qwen also disagree on how often a 32K cap persists."

- id: "arXiv:2610.20641"
  title: *abridge
  date: "2026-10"
  result: "AbridgeKV trains Qwen3-4B-Base to replace completed 512-token blocks with learned KV rows. At 128 persistent rows per block, per-layer allocation scores 43.0% avg@8 with 3.2% truncation versus 43.8% and 3.4% for full KV. R-KV at budget 4096 scores 42.6% with 31.7% truncation."
  assumption: "Each trained arm uses 2B math-response training tokens. The suite has 446 problems, eight samples per problem, and a 32K context cap. R-KV's 4096-budget arm averages 144 persistent rows per 512 generated tokens."
  endpoint: "Suite accuracy and share reaching the cap. §§3–4.1, Table 1. Paired accuracy gap to full KV is −0.8 points, 95% CI [−2.3, +0.8]."
  open: "The learned representation requires retraining. Similar answer accuracy can coexist with very different cap rates, and truncation alone does not identify repetition."
  contradicts: "Qualifies any inference that near-full-KV accuracy under eviction implies near-full-KV completion behavior."

- id: "arXiv:2610.13778"
  title: *replay
  date: "2026-10"
  result: "On Nemotron-3-Super-120B-A12B GPQA-Diamond, shared NVFP4 state reaches the budget in 20.7% of generations versus 5.7% for FP32 and loses 12.5 accuracy points. Among pairs that both finish, the loss is 2.8 points. An NVFP4 read checkpoint with FP16 or FP8 stochastic-rounded recurrence keeps the three larger models within 2 points of FP32 on all three downstream benchmarks."
  assumption: "A higher-precision recurrent checkpoint and a recent-input buffer are available. The output budget is set by model and benchmark near the FP32 completion-length 99th percentile. Capped runs are graded wrong."
  endpoint: "Cap percentage, accuracy points, mean and 90th-percentile generated tokens. §3.3 and Appendix E, Tables 12–13."
  open: "Long-input and long-output evaluations are separate. The smallest model still loses 5.6–6.7 points on GPQA with split checkpoints. No loop classification is reported in the decisive comparison."
  contradicts: "A low-precision read alone cannot explain the shared-checkpoint loss: protecting the recurrent update recovers most of it on three models."

- id: "arXiv:2610.05685"
  title: *breadth
  date: "2026-10"
  status: "Previously mapped comparison anchor"
  result: "At B=512 on Qwen3-8B AIME24/25, 2-bit BreadthKV scores 51.7% pass@1 with 40.4% capped versus 9.4% and 91.0% for fp16 SnapKV-D. Extending capped traces to 38,912 tokens finishes 25/194 BreadthKV samples and 2/437 SnapKV-D samples. Full KV finishes 22/49."
  assumption: "480 samples per arm. The nominal budget is in fp16-token equivalents. The hybrid retains more positions, with an fp16 prompt and recent tail. The continuation replays stored text, with possible token-boundary differences."
  endpoint: "Pass@1, cap share, and actual continuation outcomes. §5 and Table 11. Calibration uses 60 held-out problems × 4 samples per setting."
  open: "The comparison identifies a useful byte trade-off. It does not isolate bit-width at fixed retained positions or label every persistent cap as a loop."
  contradicts: "Under this protocol, the more elaborate joint rate-distortion allocator is statistically tied while using 27% more KV memory-time."

- id: "arXiv:2609.39185"
  title: *dither
  date: "2026-09"
  result: "Deterministic Weyl dither yields lower next-token KL to full precision than stochastic rounding in all 15 model-format cells, with relative reductions of 11–49% and a median of 31%. On Granite 4.0-H 1B with bf16 state, KL × 10³ is 0.375 for Weyl, 0.542 for stochastic rounding, and 0.426 for nearest rounding."
  assumption: "The hybrid Table 1 comparison uses 32 PG-19 books, 2,048-token prefill, and 512 matched decoding positions. Figure 1 extends the horizon to 4,096 positions on eight books."
  endpoint: "KL per position on matched text. §6.1, Table 1 and Figure 1."
  open: "This ranking has no measured conversion to free-running reasoning length, cap probability, or exact-loop rate."
  contradicts: "Stochastic rounding does not minimize this KL metric among the tested rules. Compatibility with the completion gains in Lost in Rounding remains open."

- id: "arXiv:2609.04971"
  title: *beacon
  date: "2026-09"
  result: "BeaconKV retains past queries that can identify earlier reasoning steps worth preserving. On Qwen3-4B AIME24 with a 2,048-token cache budget, 16 recent and 16 beacon queries give 64.6% accuracy versus 51.3% for 32 recent queries. Reported latencies are 4,355.7 and 4,127.2 seconds."
  assumption: "The ablation fixes the total scoring-query count at 32. All but one query assigned to beacons raises latency to 10,871.3 seconds and yields 63.5% accuracy."
  endpoint: "Answer accuracy and evaluated workload latency. §§5.2–5.3, Table 1."
  open: "Preserving access to distant steps improves answers in this setting. The table does not establish that loss of a specific distant read causes failure to close the reasoning trace."
  contradicts: "The recent-query-only allocation loses 13.3 accuracy points in the matched query-count comparison."

- id: "arXiv:2608.15797"
  title: *rescue
  date: "2026-08"
  result: "KV-Rescue aborts high-entropy or highly compressible base-model candidates, adds candidates from a full-context helper, and uses a process reward model to select a step. At eviction budget 64 it recovers an average 87% of accuracy lost to eviction across five math benchmarks. In the 7B, N=8 cost comparison, it reduces base-model tokens by 43% on average."
  assumption: "Stepwise best-of-N decoding, access to a full-context helper, and a candidate scorer. Only base candidates undergo degeneration screening."
  endpoint: "Fraction of eviction-induced accuracy loss recovered and base-model tokens per problem. Online detector, equations 5–7, Table 1, and Appendix Table 5."
  open: "The 43% denominator excludes helper tokens. Aborting one candidate leaves the remaining candidates available; it does not decide when a single compressed trace has enough information to answer."
  contradicts: "Direct counterexample to a broad claim that no method detects loops online or exits early under KV eviction."

- id: "arXiv:2607.11317"
  title: *cusum
  date: "2026-07"
  result: "On rescored INT4 traces, an uncertainty-plus-verbatim-repetition alarm reaches precision 0.61 and recall 0.46 at a 0.38 bad-trace base rate. It fires on 28% of traces. The intervention pilot moves accuracy from 63% to 69% at 28% more tokens, paired p=0.18."
  assumption: "DeepSeek-R1-Distill-Qwen-1.5B, GSM8K, one seed, 100 items. Healthy FP16 traces supply the calibration threshold. The calibrated detector result is offline rescoring."
  endpoint: "Bad-trace classification, alarm fraction, answer accuracy, and token cost. §§6.1, 6.3 and 7."
  open: "Empirical false-alarm rate is about 0.20 at nominal 0.05. The authors identify the need for a strict disjoint calibration/evaluation split. They do not report separate advance prediction of caps and loops for alternative KV/state allocations."
  contradicts: "Centered sampled-token log probability can remain silent during confident repetition; its centering gives it zero conditional mean under the model's own sampling law."

- id: "arXiv:2512.12008"
  title: *hold
  date: "2025-12"
  result: "On R1-Distill-Qwen-7B MATH500, mean output length is 1,729 tokens with full KV, 1,768 with H2O, 1,794 with SnapKV, 1,967 with K-norm, and 1,698 with StreamingLLM. Eviction changes mean length in either direction."
  assumption: "Appendix A.1 averages the compressed-method lengths across cache budgets. The experiments study constant-size eviction on short-prompt reasoning tasks."
  endpoint: "Mean generated tokens, rounded to whole tokens here. §3.1, §4 and Appendix A.1, Table 7."
  open: "Budget averaging hides the per-budget response. A mean length gives neither cap incidence nor the proportion of traces with periodic repetition."
  contradicts: "A universal claim that eviction always lengthens output is inconsistent with the StreamingLLM row."

- id: "arXiv:2512.07993"
  title: *skip
  date: "2025-12"
  result: "SkipKV uses sentence-level redundancy for selective KV retention and generation. The author release reports maximum generation-length reductions on R1-Qwen-7B of 28% on AIME24, 15% on MATH500, and 7% on LiveCodeBench. One matched correct-answer example has three revalidations versus five for R-KV."
  assumption: "The percentages are maxima from task-specific curves. The paper's separate serving test uses an A100-40GB, an 8,192-token generation limit, and a 512-token KV budget."
  endpoint: "Generated-token reduction and throughput. Figures 1–4, serving Table 1, and the official repository's Generation Length Curves."
  open: "Repeated revalidation can be useful. The worked example does not distinguish benign repetition from an absorbing loop or calibrate a future cap probability."
  contradicts: "The multi-batch comparison finds length and accuracy costs for token-level R-KV that its single-batch accuracy result does not expose."

- id: "arXiv:2510.08525"
  title: *rlkv
  date: "2025-10"
  result: "RLKV learns which heads need full history from reasoning rollouts. On the 64K-input LongReason subset, Llama-3.1-8B-R1 reaches 52.5% at sparsity 0.4 versus 49.25% for full attention and 48.75% for DuoAttention. At sparsity 0.8, RLKV falls to 15.0%."
  assumption: "The adapters train on rollouts capped at 8K and are tested at 70K context. Local heads use sink and recent tokens; the head assignment is learned before evaluation."
  endpoint: "Task accuracy at specified cache sparsity, with separate analysis of repetitive, incorrect, and overlength failures. §4, Tables 1–2 and error-mode analysis."
  open: "Training can account for downstream reasoning behavior, but the deployed assignment does not promote a head when an individual trace begins to loop."
  contradicts: "On Qwen3-4B-Thinking at sparsity 0.2, KVZip scores 71.25% and RLKV 68.5%; the long-context table does not support dominance at every operating point."
```

## What is open

1. **KV precision, length, loops, and termination.** The closest byte-matched study already continues capped traces and reports exactly how many finish. What remains unresolved is the effect of changing KV precision **at the same retained positions** on three distinct outcomes: ordinary completion, delayed completion, and persistent periodic repetition. BreadthKV changes both token coverage and precision. [BreadthKV, §5 and Table 11](https://arxiv.org/html/2610.05685)

2. **Early exit under compressed memory.** Candidate-level early exit exists. The missing comparison is a single-trace stop-or-continue decision under KV or state compression that reports premature exits on solvable items, final-answer accuracy, and total runtime memory including any helper. KV-Rescue screens only base candidates and can continue from a full-context helper. [KV-Rescue, equations 5–7 and Table 1](https://arxiv.org/html/2608.15797)

3. **Loop-aware eviction or precision promotion.** Sentence repetition already drives eviction, and uncertainty already changes the amount pruned. I found no matched-memory result in which an impending-loop signal promotes specific KV entries or heads, with an ablation showing fewer persistent loops at the same byte budget. The closest evidence measures generation length for sentence-aware eviction and accuracy for reversing uncertainty-guided pruning. [SkipKV, Figures 2–4 and official results](https://github.com/TTTTTTris/SkipKV) · [RoCoKV, §3.4, Table 2](https://arxiv.org/html/2611.25433)

4. **Recurrent rounding in hybrids.** State-only rounding effects, head-selective recovery, and low-precision checkpoint feedback all have published evidence. The unfilled comparison couples them to attention-KV allocation under fixed quantized weights and equal measured runtime memory, with both long input and long output. Which cap hits persist also depends on the model, so a single aggregate cap rate cannot settle this comparison. [Lost in Rounding, Tables 2–3](https://arxiv.org/html/2611.12127) · [ReplaySSM, Tables 12–13](https://arxiv.org/html/2610.13778)

5. **Calibration that predicts generation failure.** A calibrated online failure alarm exists, and end-to-end calibration already selects KV bit-width. I found no disjoint, held-out evaluation showing that a short prefix predicts **separate eventual cap and loop probabilities** across KV or state allocations, with reported lead time and false-alarm rate. This distinction matters because a detector can recognize repetition after it starts, and an allocator can select a width by running calibration problems to completion. Neither result establishes advance prediction. [Calibrated e-CUSUM, §§6.3–7](https://arxiv.org/html/2607.11317) · [BreadthKV, §3, end-to-end calibration](https://arxiv.org/html/2610.05685)