```text
VERDICT: GO — Whether extending high precision through the prompt and early generated blocks improves MATH and ZebraLogic accuracy over the strongest final-length static allocation at equal measured peak memory remains open, size unknown.

The positional rule itself has precedent. The unresolved question is whether it earns its bytes.

Steps
1. Fix the cache budget and maximum output length.
2. Calculate the capacity remaining after reserving low precision through the final token.
3. Assign that capacity permanently to the earliest blocks by absolute position.
4. Measure actual peak memory and long-generation accuracy against optimized static alternatives.

Closest published work

Kitty, November 2025
https://arxiv.org/pdf/2511.18643
Table 2, p. 4: “the initial 32 tokens are preserved in full precision.”
Qwen3-8B MATH-Algebra rises from 47.29 to 74.92 with this change. This establishes the positional intervention, but the extra bytes are unmatched, accuracy is simulated, and the protected span is fixed.

KVSink, August 2025
https://arxiv.org/html/2508.04257v1
§5.1: “We compare the PPL reduction achieved by KVSink and PFN using the same number of tokens for preservation”.
Its Preserve-First-N baseline sweeps 0–20 tokens. Figure 9 compares positional and detected sinks on perplexity. This directly anticipates step 3.

PM-KVQ, May 2025, revised July 2026
https://arxiv.org/pdf/2505.18610
§3.1, p. 4: “Once the memory budget is fully utilized, we apply a bit-width shrinking strategy”.
It exploits temporary capacity during reasoning, then requantizes existing entries. Appendix C.8 explains why shorter outputs benefit. Its block allocation concerns transformer layers.

MultiAlloc, October 2026
https://arxiv.org/pdf/2610.18642
§4, pp. 5–6: “tokens with higher importance scores are stored in high precision”.
It jointly budgets layer precision and preserved tokens per group. Table 1 reports 46.35 versus PM-KVQ’s 44.95 at 423 MB across other tasks.

Spend Bytes on Breadth, October 2026
https://arxiv.org/pdf/2610.05685
§3: “The prompt is kept in full and not counted, for every method.”
It tests long mathematical reasoning with simulated byte-matched decode compression, protecting recent tokens and evicting others. It excludes the proposed prompt cost.

Need and decisive comparison

Reasoning-model operators already face substantial low-bit accuracy losses. Compare against tuned Preserve-First-N/KIVI, optimized static layer and K/V allocations including MultiAlloc, and progressive PM-KVQ. Include prompt storage, metadata, residual buffers and temporary allocations in measured peak.

A permanent positional schedule itself belongs to the static feasible set. Define the comparator’s restrictions explicitly. Otherwise beating the best static plan is logically impossible.

IDs — full text inspected
arXiv:2511.18643 | part | Step 3, fixed 32-token prefix.
arXiv:2508.04257 | same | Step 3, Preserve-First-N baseline.
arXiv:2505.18610v2 | part | Step 2, subsequently shrinks existing entries.
arXiv:2505.18610 | part | Same progressive method, earlier version.
arXiv:2610.18642 | part | Step 2, importance-ranked preservation.
arXiv:2610.05685 | part | Step 4, prompt excluded.
arXiv:2612.14202 | part | Implements mixed-precision policies across cache regions.

IDs — supplied listings only
arXiv:2509.08315 | different | Optimizes retained tokens across layers.
arXiv:2610.25431 | different | Layer eviction budgets.
arXiv:2609.07966 | part | Selects whole-request configurations under peak constraints.
arXiv:2611.29497 | part | Online compression actions under a cap.
arXiv:2603.08727 | part | Importance-based demotion and eviction.
arXiv:2608.23599 | part | Attention-driven page demotion.
arXiv:2510.01290 | part | Thought-dependent precision.
arXiv:2608.07855 | part | Lifecycle-dependent compression.
arXiv:2609.03430 | part | Prompt protection with decode eviction.
arXiv:2610.19605 | part | Static key-channel precision.
arXiv:2502.04420 | part | Static layer-wise K/V precision.
arXiv:2506.08018 | part | Gradient-based layer precision.
arXiv:2402.02750 | part | Protects recent entries.
arXiv:2403.01241 | part | Preserves pivot-token cache.
arXiv:2505.10938 | part | Protects outlier tokens.
arXiv:2605.08317 | part | Rate-distortion allocation.
arXiv:2605.06675 | part | Optimizes mixed-bit allocation.
arXiv:2512.19206 | part | Query-dependent precision.
arXiv:2608.28911 | part | Semantic token allocation.
arXiv:2609.32663 | different | Relative-distance retention.
arXiv:2612.18060 | part | Workload-driven precision reclamation.
arXiv:2609.33536 | part | Runtime fidelity adjustment.
arXiv:2606.08635 | different | Transfer precision.
arXiv:2606.03458 | different | Corrects accumulated quantization error.
arXiv:2510.10964 | part | Memory-optimal reasoning comparisons.
OpenReview:b6qQmQ2F13 | part | Same reasoning trade-off.
arXiv:2512.01953 | part | Measured system memory frontier.
2026.eacl-industry.9 | part | Same systems comparison.
doi:10.18653/v1/2026.eacl-industry.9 | part | Same systems comparison.
ACL:2026.eacl-industry.9 | part | Same systems comparison.
rStation:kv_cache_pareto_frontier/1 | part | Question-selected higher-precision pages.
rStation:kv_cache_pareto_frontier/8 | part | Static baseline frontier.

Access limitation — KVSink PDF would not open. Its full HTML, including experiments and appendices, opened successfully.
```