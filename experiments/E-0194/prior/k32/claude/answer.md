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
