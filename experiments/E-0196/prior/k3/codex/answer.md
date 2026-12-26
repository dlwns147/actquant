```text
VERDICT: GO — Whether a length-conditioned, permanently protected KV prefix improves MATH and ZebraLogic accuracy over both the best feasible static allocation and progressive quantization at equal measured peak memory remains unmeasured; size unknown.

DECISION CHAIN
1. Observe prompt length, planned output length and available cache bytes before decoding.
2. Reserve low-precision storage through the planned last token. Spend the remaining bytes on the earliest contiguous blocks.
3. Freeze their precision assignments throughout generation.
4. Compare long-output accuracy at equal actual peak memory.

CLOSEST WORKS

Kitty (2025-11), §3.1, Table 2
https://arxiv.org/pdf/2511.18643
“Algorithm names ending with an asterisk (*) indicate that the initial 32 tokens are preserved in full precision.”
Qwen3-8B MATH-Algebra rises from 47.29 to 74.92 with this intervention. This establishes substantial prefix protection benefits, using a constant cutoff and additional storage.

PM-KVQ (2026-07 revision), §3.1, Appendix C.8
https://arxiv.org/pdf/2505.18610
“although the KV cache eventually shrinks to Fbit, the first 16K tokens are generated using a higher-precision KV cache.”
Shares horizon-based budgeting and early error mitigation. Previously written entries lose precision. Its block allocation operates across transformer layers.

MultiAlloc (2026-10), §4, Table 1, Appendix D
https://arxiv.org/pdf/2610.18642
“tokens with higher importance scores are stored in high precision”
Static preservation capacities are optimized offline across layers. At 423 MB, MultiAlloc averages 46.35 versus PM-KVQ’s 44.95 across GPQA, GSM8K and LongBench-v2. This leaves the proposed long-generation comparison open.

MetaKV (2026-09), §2.3, Figure 1
https://arxiv.org/pdf/2609.07966
“The accuracy LightGBM then predicts which surviving candidate is most likely to answer correctly.”
Selects a configuration per prompt under predicted peak-memory and latency constraints, without deriving a chronological precision boundary.

Spend Bytes on Breadth (2026-10), §3, Table 2
https://arxiv.org/pdf/2610.05685
“The prompt is kept in full and not counted, for every method.”
Tests decode precision versus retention on MATH500. Its accounting excludes the protected prompt.

LOCAL IDS
† = local listing only. ‡ = PDF inaccessible; HTML opened.

arXiv:2505.18610v2 | part | Progressive historical requantization.
arXiv:2505.18610 | part | Original progressive method.
arXiv:2511.18643 | part | Fixed 32-token protected prefix.
arXiv:2508.04257 ‡ | part | Sink protection; sinks can occur beyond the prefix.
arXiv:2403.01241 † | part | Full-precision reusable pivot prefix.
arXiv:2610.18642 | part | Offline layer and token preservation budgets.
arXiv:2609.07966 | part | Per-request configuration selection.
arXiv:2610.05685 | part | Decode byte budget excludes prompt.
arXiv:2607.16892 † | part | Output-length-based reservation without precision assignment.
arXiv:2510.01290 † | part | Thought-dependent precision; PDF and mirror failed.
arXiv:2610.19605 † | part | Pair-norm-based key precision.
arXiv:2502.04420 † | part | Static layer-wise precision search.
arXiv:2506.08018 † | part | Gradient-based layer allocation.
arXiv:2608.28911 | part | Semantic token ranking.
arXiv:2608.23599 † | part | Attention-driven precision demotion.
arXiv:2605.08317 † | part | Joint rate-distortion eviction and quantization.
arXiv:2605.06675 † | part | Rate-distortion precision allocation.
arXiv:2512.19206 † | part | Query-aware mixed precision.
arXiv:2505.10938 † | part | Outlier-token selection.
arXiv:2612.22714 † | part | Query-calibrated precision.
arXiv:2606.08635 † | part | Per-token transfer precision.
arXiv:2608.07855 † | different | Commit-triggered compression.
arXiv:2612.18060 † | different | Runtime memory reclamation.
arXiv:2612.14202 † | part | Mixed-precision serving infrastructure.
arXiv:2611.29497 † | different | Online utility-based compression.
arXiv:2603.08727 † | different | Online importance-based management.
arXiv:2605.23200 † | different | Attention-mass-based retention.
arXiv:2609.32663 † | different | Relative-distance retention.
arXiv:2402.02750 † | part | Low-bit cache with recent residual buffer.
arXiv:2609.37988 † | part | Context-dependent compression selection.
arXiv:2510.10964 † | part | Memory-optimal reasoning configurations.
OpenReview:b6qQmQ2F13 † | part | Weight, cache and reasoning-budget tradeoffs.
rStation:kv_cache_pareto_frontier/1 † | part | Question-guided high-precision pages.

NEED AND DECISIVE TEST

Memory-constrained reasoning deployments have a demonstrated accuracy problem. Kitty measures a 27.63-point recovery, but that cannot establish the incremental benefit of choosing prefix length.

Compare against tuned fixed-prefix KIVI, MultiAlloc, progressive-only PM-KVQ and full PM-KVQ. Include metadata, buffers and transient allocations in measured peak bytes.

Crucially, the proposed policy itself belongs to the static family for each fixed horizon. It cannot beat an exhaustive per-request static oracle containing it. Specify whether the competing static plan is shared across requests. The actionable question is whether conditioning on lengths improves that shared policy and beats progressive decoding.
```