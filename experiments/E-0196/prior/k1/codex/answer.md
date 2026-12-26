```text
VERDICT: GO — Size unknown. Whether delaying 4→2-bit compression improves held-out answer accuracy over the best static KVarN allocation at 185 MB measured peak remains unresolved. The compression schedule itself is published.

Steps
1. Fix the codec, blockwise random signs, maximum length and peak KV budget.
2. Store four-bit blocks while capacity permits. Downgrade existing blocks when full.
3. Compare against the best static allocation fitting the final context and progressive quantization alone.
4. Score unseen MATH and ZebraLogic answers with natural termination and one enforced conclusion.

Closest works — full texts opened

PM-KVQ, July 2026 revision
https://arxiv.org/pdf/2505.18610
§3.1: “Once the memory budget is fully utilized, we apply a bit-width shrinking strategy to accommodate more tokens”
This is step 2, including 4→2. Table 2 reports AIME24 pass@1 of 40.00 versus KIVI’s 32.08 on Qwen-7B. Appendix C.8 discusses early precision. Neither establishes the gain against optimized static KVarN.

MultiAlloc, October 2026
https://arxiv.org/pdf/2610.18642
§1: “All allocation decisions are derived offline and applied as a static inference-time policy”
Table 1, Llama-3-8B, 423 MB: “PM-KVQ (ICLR 2026) 423 MB 30.30 79.98 24.56 44.95” versus MultiAlloc’s 46.35 average. Static wins by 1.40 points across GPQA, GSM8K and LongBench-v2. Different tasks and budget.

KVarN, June 2026
https://arxiv.org/pdf/2606.03458
Table 1, Qwen3-4B: “KVarN (ours) 2/2 2.3 ✓ 60.0±1.1 12 408±334 79.2±0.4 3925±38”
MATH500 accuracy exceeds KIVI by 1.4 points. Establishes a stronger codec, without testing delayed compression.

Spend Bytes on Breadth, October 2026
https://arxiv.org/pdf/2610.05685
Table 8: “Qwen3-8B 512 115 17 (15%) 43.3 → 50.4”
Forced conclusions recover 17 capped calibration runs. §5.8 finds almost no recovery on R1 models. Simulated quantization, eviction hybrids and retrospective truncation leave step 4 open.

Downshift, December 2026
https://arxiv.org/pdf/2612.18060
Appendix B, Table 6: “Each row holds every request at one KV format, with no serving load.”
Actual pressure-driven reclamation, but its accuracy comparison fixes precision.

File IDs — listing only unless covered above
arXiv:2505.18610 | same | capacity-triggered progressive shrinking, step 2
arXiv:2505.18610v2 | same | revised progressive shrinking, step 2
arXiv:2606.03458 | part | variance-normalized codec, step 1
arXiv:2610.18642 | part | optimized static versus progressive, step 3
arXiv:2610.05685 | part | equal-byte reasoning and forced conclusion, steps 3–4
arXiv:2612.18060 | part | physical precision demotion, step 2
arXiv:2608.23599 | part | monotone page demotion, perplexity endpoint
arXiv:2603.08727 | part | cap-triggered demotion plus eviction
arXiv:2611.29497 | part | constant-budget reasoning with merging and eviction
arXiv:2609.33536 | part | memory-shortage precision reduction
arXiv:2612.14202 | part | mixed-precision serving infrastructure
arXiv:2610.19605 | part | static mixed key precision on long outputs
arXiv:2510.01290 | part | thought-dependent quantization
arXiv:2512.19206 | part | query-dependent mixed precision
arXiv:2608.28911 | part | importance-based allocation around two bits
arXiv:2502.04420 | part | static layer sensitivity search
arXiv:2506.08018 | part | gradient-based layer allocation
arXiv:2605.06675 | part | static rate-distortion allocation
arXiv:2605.08317 | part | joint eviction and bit allocation
arXiv:2612.22714 | part | calibrated mixed precision
arXiv:2611.10096 | part | multi-agent mixed precision versus PM-KVQ
arXiv:2609.07966 | part | peak-budget selection at admission
arXiv:2402.02750 | part | static two-bit cache with residual window
OpenReview:Ha1JYBbjAn | part | equal-cost head precision and scale timing
OpenReview:yjr2jX41qO | part | channel-selective precision
rStation:kv_cache_pareto_frontier/1 | part | question-guided four-bit page selection
rStation:kv_cache_pareto_frontier/4 | different | sparse reads from resident cache
rStation:kv_cache_pareto_frontier/8 | part | held-out cache frontier and cost accounting
arXiv:2610.11245 | different | reduced read precision retains stored bits
arXiv:2608.02691 | part | optimized INT2 rotation
arXiv:2612.16389 | part | streaming block-dependent precision
arXiv:2510.10964 | part | memory-optimal reasoning comparison
OpenReview:b6qQmQ2F13 | part | same reasoning frontier
2026.findings-acl.201 | part | offline hybrid allocation
ACL:2026.findings-acl.201 | part | offline hybrid allocation
acl:2026.findings-acl.201 | part | duplicate hybrid allocation listing
arXiv:2612.11997 | part | forced recovery after weight compression
arXiv:2609.03633 | part | enforced termination can fail
arXiv:2512.12008 | different | reasoning eviction and length inflation
arXiv:2608.04771 | different | eviction-induced generation growth
arXiv:2605.23200 | different | retained-position allocation
arXiv:2610.03007 | different | eviction and cap-hit comparison

Need and decisive comparison

Memory-constrained reasoning operators already use progressive shrinking or static allocation. The published reversal against MultiAlloc makes the choice consequential.

First measure paired accuracy differences under both endings, counting packed blocks, scales, signs, residuals and conversion workspace at peak. Tune static layer/token allocations separately on development data. Include uniform KVarN, MultiAlloc-style static KVarN, and PM-KVQ-style progressive KVarN. If the proposed policy equals that last arm, there is no separate algorithmic contribution.
```