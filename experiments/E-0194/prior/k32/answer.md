# Codex: GO
```text
VERDICT: GO — Size unknown. Nobody I found measures whether sacrificing retained KV tokens for higher recurrent precision improves hybrid-model accuracy at equal runtime bytes after eviction, or where that choice reverses with output length.

THE CLAIM, STEP BY STEP
1. Before generation, estimate output length and reserve a fixed memory budget.
2. Choose recurrent precision and consequently the number of resident KV blocks.
3. Store the recurrent state at that precision from the beginning.
4. Evict oldest blocks when full. Expect precision to become more valuable because recurrence carries discarded history.
5. Optimize final answer quality by generation horizon.

CLOSEST WORKS

Shin, Joint KV-Cache and Recurrent-State Quantization (Nov 2026)
https://arxiv.org/pdf/2611.38968
§8 says “bits should be removed from the KV cache first and the state should keep its bits.” Already publishes joint allocation and length dependence. Eq.14 varies two bit-widths at fixed context length, without eviction. Its full-precision feedback residual is excluded from cache accounting.

Lu et al., ReSink (Dec 2026)
https://arxiv.org/pdf/2612.32186
Table 5b, Qwen3.8-27B, mid-reasoning window eviction, mean score and loop rate:
“Vanilla ... 67.34 17.2%”
“RESINK ... 72.21 9.2%”
Repairs the eviction boundary while carrying recurrent state. No precision allocation.

Cannot Forget, Cannot Stop (Dec 2026)
https://arxiv.org/pdf/2612.29580
§4.4 says “With writes on an fp16 grid, our store matches fp32 on every Gated DeltaNet model.” Establishes accumulated rounding damage and a cheaper remedy. No KV exchange.

Li, Spend Bytes on Breadth (Oct 2026)
https://arxiv.org/pdf/2610.05685
§4, p.4 says “keep the most accurate b for each model and budget, breaking ties toward fewer bits.” Calibrates retained count against KV precision during generation. No recurrent state.

DeLise & Cromelin, Thinking Outside the Box (Sep 2026)
https://arxiv.org/pdf/2609.34049
Experiment 1, Fig.3, after code eviction, reports “82% for Llama 8B, 97% for Mistral 7B”. Retained contextualized KV can itself transmit discarded information. The exclusive-memory premise fails generally.

NEED AND DECISIVE COMPARISON

Hybrid serving operators face real eviction-induced reasoning failures. ReSink already recovers 4.87 mean points. That is not an estimate of the proposed gain.

Compare ReSink plus calibrated BreadthKV-style retention and decay-preserving state storage against an exhaustive equal-peak-byte split grid, charging residuals and metadata. Cross eviction/no eviction with early/late precision protection and prespecified generation caps. Measure accuracy, loops and retrieval. Realized length is itself affected by rounding. First establish whether eviction increases the marginal benefit of precision beyond ordinary accumulation.

FILE IDS
F = full-text evidence above. P = PDF inspected partially. L = listing only. No selected PDF failed to open.

arXiv:2611.38968 | part | F joint bit allocation, fixed token count
arXiv:2610.05685 | part | F KV precision versus retention
arXiv:2612.29580 | part | F recurrent precision and stopping
arXiv:2609.34049 | part | F alternative post-eviction memory
arXiv:2612.21548 | part | P window restriction during training
arXiv:2612.20573 | part | P isolates recurrent recall
arXiv:2611.12127 | part | P precision from generation start
arXiv:2611.07552 | part | P recurrent rank allocation
arXiv:2609.30950 | part | P recurrent quantization error
arXiv:2612.01267 | part | P memory roles and state compression
arXiv:2610.39931 | part | P sliding window of recurrent writes
2026.findings-emnlp.2061 | part | L memory ablation
arXiv:2609.04434 | part | L memory ablation
arXiv:2609.02029 | part | L hybrid history windows
arXiv:2611.01909 | part | L recurrent query construction
arXiv:2612.23920 | part | L recurrent information reaches KV
arXiv:2609.32942 | part | L hybrid retrieval handoff
arXiv:2612.08134 | part | L memory interventions
OpenReview:b47jrUdTcU | part | L recurrent signals select KV
arXiv:2610.14754v2 | part | L recurrent signals select KV
arXiv:2610.14754 | part | L same eviction mechanism
arXiv:2609.27470 | part | L recurrent-guided video eviction
arXiv:2605.25475 | part | L latent memory of evictions
arXiv:2607.29591 | part | L reconstructs omitted attention
arXiv:2608.15797 | part | L repairs reasoning after eviction
arXiv:2605.08317 | part | L joint KV eviction and quantization
2026.findings-acl.201 | part | L joint KV eviction and quantization
ACL:2026.findings-acl.201 | part | L same KV tradeoff
acl:2026.findings-acl.201 | part | L same KV tradeoff
arXiv:2510.10964 | part | L equal-memory reasoning comparisons
arXiv:2510.01290 | part | L thought-adaptive KV compression
arXiv:2505.18610v2 | part | L progressive KV precision
arXiv:2505.18610 | part | L progressive KV precision
arXiv:2611.29497 | part | L constant-budget reasoning cache
arXiv:2603.08727 | part | L adaptive KV budgeting
arXiv:2607.16892 | part | L predicted output reservation
arXiv:2607.05316 | part | L remaining-length prediction
arXiv:2612.18060 | part | L workload-dependent KV precision
arXiv:2608.27513 | part | L decay-based state precision
arXiv:2609.38169 | part | L temporal state-error allocation
arXiv:2610.15709 | part | L preserves recurrent updates
arXiv:2610.15139 | part | L state quantization feedback
NeurIPS2026-LCFM-173810 | part | L same feedback mechanism
NeurIPS2026:173810 | part | L same feedback mechanism
arXiv:2609.39185 | part | L state rounding remedy
arXiv:2610.29545 | part | L four-bit recurrent storage
arXiv:2611.01864 | part | L recurrent quantization
arXiv:2612.12939 | part | L memory-horizon state pruning
arXiv:2611.40077 | part | L recurrence changes output length
arXiv:2612.07603 | part | L protects active state
sglang#51531 | part | L deployed state precision choice
rStation:kv_cache_pareto_frontier/9 | part | L recurrent cost crossover
arXiv:2612.17776 | different | L prefix reuse scheduling
arXiv:2609.33477 | different | L suffix replay for prefix caching
arXiv:2608.30310 | different | L replay of cached prefixes
arXiv:2612.22039 | different | L rollout working-set scheduling
```

# Claude: GO
```
VERDICT: GO — No one has measured how a hybrid's accuracy changes when you trade recurrent-state bits against kept attention tokens under a fixed cap with oldest-first eviction, or whether output length changes that trade. Size unknown, so this is the first measurement. The open question is whether anything beats "8-bit state (6-bit with error feedback), every other byte to the window."

Steps of the method
(1) Fixed memory cap; the oldest attention blocks are dropped once it is full.
(2) Claim: the recurrent state is then the only memory of the dropped tokens.
(3) Decision: give the state more bits from the start.
(4) Choose the window-versus-state-precision split by output length.

Closest works
- arXiv:2611.38968, Joint KV-Cache and Recurrent-State Quantization (2026-11; HTML opened). Shares steps 3 and 4 without eviction. "the state should be the last memory to lose bits at long context, and the KV cache the first" (§6.3). "the state needs 8 bits to come within 0.02 nats of bf16" (§1). With error feedback, "every state bit-width from 6 bits up is statistically indistinguishable from bf16 on GSM8K" (§6.6). The split comes from a measured grid ("reading off the Pareto frontier", §4.5) and depends on context length (crossover 768 tokens on Qwen3.5-4B), not output length. It does no eviction (§2 Scope). Differs at steps 1–2.
- arXiv:2612.11620, What Learned KV-Cache Compensation Actually Repairs (2026-12; HTML opened, first 100K characters). Asks step 2 directly: "whether a summary of the discarded tokens is worth more than the same memory spent on keeping more recent tokens" (§5.2). "the same state beats the equal-memory window by 0.19–0.24 nats" (§5.2). The state is bf16 only; state precision is never studied and output is a fixed 1,024 tokens. Differs at steps 3–4.
- arXiv:2505.23666, LoLA (2025-05, TMLR 2026-06; HTML opened). Splits memory across a sliding window, a sparse cache and the linear state. "η and λ are hyper-parameters" (§3); at an equal 128 tokens, S-NIAH accuracy is 1.4% versus 69.4% (Table 1). There is no state precision and no rule tying the split to length. Differs at steps 3–4.
- arXiv:2609.04434 (on file, only the note read). Recurrent-only list indexing scores 0%; language following keeps 70%. So step 2 holds only for non-exact content.

Ids from the files
2611.38968 part (3, 4) | 2612.11620 part (2) | 2609.04434 / 2026.findings-emnlp.2061 part (2) | 2612.23920 part (2) | NeurIPS2026-LCFM-173810 part (3: at 32K decode its allocation policy is "worth no more than dropping the state") | 2611.12127 part (3) | 2612.29580 part (3) | 2604.12374 part (3) | 2610.39931 part (3) | 2610.14754 different (eviction scoring, step 1) | 2609.27470 DeltaS different (1) | 2612.20844 different (1) | 2605.25475 IndexMem part (2, trained) | 2603.08727 ARKV different (1, precision versus eviction, KV only) | 2026.findings-acl.201 HqeKV different (1, KV only) | 2510.10964 part (4, dense models only) | 2512.12008 different (1)

Is the need real
Partly. SGLang and vLLM split memory between a fixed Mamba pool and a KV pool (PyTorch blog, seen only in a listing). Today's practice is 8-bit state or bf16 by default, with KV compressed first. At long context the state's bytes are small, so the trade only matters when the cap is tight. On Qwen3.5-4B, raising the state from 8 to 16 bits costs about 384 bf16 KV tokens. No one has shown that the trade moves accuracy.

Strongest baseline a plan must beat
The 2611.38968 recipe: 6–8-bit state with error feedback and every remaining byte to the KV window, under StreamingLLM-style or SnapKV-style eviction. Second comparison: 2612.11620's equal-memory window versus state.

Not opened: the 2611.38968 PDF (unreadable binary, HTML used instead), the second part of 2612.11620, the SGLang blog, and the EMNLP survey (listing only).
```

Sources:
- [Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs (arXiv 2611.38968)](https://arxiv.org/html/2611.38968)
- [What Learned KV-Cache Compensation Actually Repairs (arXiv 2612.11620)](https://arxiv.org/html/2612.11620)
- [LoLA: Low-Rank Linear Attention with Sparse Caching (arXiv 2505.23666)](https://arxiv.org/html/2505.23666v2)
- [Hybrid models meet SGLang (PyTorch blog)](https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/)

