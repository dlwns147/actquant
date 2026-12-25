```text
VERDICT: GO
The KV-first rule is published, but whether demoting a live recurrent state buys additional usable context at acceptable accuracy under a true shared memory cap remains open. Size unknown.

Steps
1. Observe occupied bytes as decoding advances.
2. When the next allocation would overflow, downgrade resident KV blocks.
3. Exhaust the selected KV precision reductions before reducing recurrent-state precision.
4. Spend reclaimed bytes on additional low-precision KV blocks.

Closest works

PM-KVQ (2026-07 revision)
https://arxiv.org/html/2505.18610v2
§3.1: “Once the memory budget is fully utilized, we apply a bit-width shrinking strategy to accommodate more tokens by progressively reducing the bit-width of the existing KV Cache.”
Already does steps 1–2 and 4. No recurrent state.

Joint KV-Cache and Recurrent-State Quantization (2026-11)
https://arxiv.org/html/2611.38968v1
§8: “bits should be removed from the KV cache first and the state should keep its bits.”
Already establishes the ordering at long context. Recommends reducing state with error feedback before KV2. Static simulated configurations. Figure 1 explicitly retains a full-precision residual outside reported cache accounting.

Downshift (2026-12)
https://arxiv.org/html/2612.18060v1
§3.4: “When a running request fails to allocate, Downshift computes the block shortfall and reclaims blocks from other running requests by demoting them.”
Implements physical reclamation across requests. No recurrent-state decision.

StateTier (2026-12)
https://arxiv.org/html/2612.07603v1
§3.2: “Each running request owns exactly one fp32 state.”
Shares one byte pool with KV but compresses resting checkpoints. Table 1 reports Qwen3.5-9B zero-shot MATH-500 losses of 11.1 points for running bf16 versus 0.6 for StateTier.

ARKV (2026-03)
https://arxiv.org/html/2603.08727v1
§IV-F: “At each step, tokens outside a protected window of size W are reassigned as follows:”
Ranks tokens for retention, quantization and eviction rather than waiting for overflow.

IDs (remaining entries marked L were assessed from local listings only)

arXiv:2505.18610v2 | same | KV-only method, steps 1–2,4
arXiv:2505.18610 | same | original PM-KVQ record
arXiv:2611.38968 | part | joint ordering, static widths
arXiv:2612.18060 | part | pressure-triggered physical KV reclamation
arXiv:2612.07603 | part | shared pool, protects running state
arXiv:2603.08727 | part | continuous token reassignment
arXiv:2609.33536 | part | L, pressure-driven KV fidelity
arXiv:2611.29497 | part | L, overflow triggers competing compression actions
arXiv:2608.23599 | part | L, one-way page demotion
arXiv:2612.14202 | part | L, mixed-precision KV runtime
arXiv:2607.16184 | part | L, trades expert-weight precision for KV capacity
arXiv:2610.05685 | part | L, KV precision versus token count
arXiv:2610.18642 | part | L, budgeted KV precision
arXiv:2605.08317 | part | L, rate-distortion allocation with eviction
arXiv:2605.06675 | part | L, KV rate-distortion allocation
arXiv:2609.07966 | different | L, selects whole-prompt configuration
arXiv:2610.25431 | different | L, offline layer allocation
arXiv:2609.02029 | part | L, hybrid head residency
OpenReview:b47jrUdTcU | different | L, recurrent signals guide retention
arXiv:2610.14754v2 | different | L, recurrent signals guide eviction
arXiv:2610.14754 | different | L, same GateSight record
rStation:kv_cache_pareto_frontier/1 | part | L, mixed-width hybrid pages
rStation:kv_cache_pareto_frontier/9 | part | L, recurrent-state crossover accounting
arXiv:2611.07552 | different | L, fixed state projection ranks
arXiv:2608.27513 | part | L, recurrent precision allocation
arXiv:2610.39931 | part | L, recurrent allocation and write windows
arXiv:2609.30950 | part | L, recurrent storage distortion
arXiv:2610.15709 | part | L, preserving low-bit state updates
github:tomalmog/carrykernel | part | L, explicitly charges residual bytes
arXiv:2612.17776 | different | L, joint checkpoint reuse
arXiv:2611.26153 | different | L, state migration and scheduling
arXiv:2610.11245 | different | L, changes reads without reclaiming storage
arXiv:2607.16892 | different | L, output-length reservation
2026.findings-acl.201 | part | L, offline quantization/eviction
ACL:2026.findings-acl.201 | part | L, same HqeKV record
acl:2026.findings-acl.201 | part | L, same HqeKV record

Need and decisive comparison

Hybrid serving operators face a real capacity/accuracy trade-off. Joint quantization §6 reports GSM8K falling from 60.0% to 34.5% with eight-bit state, recovering to 60.0% with feedback. That does not measure late demotion.

Compare against PM-KVQ with protected running state, Downshift-style in-place reclamation, StateTier, and the best static joint split. Measure additional completed tokens and paired answer accuracy at identical packed peak bytes, including residuals, scales and conversion workspace. Derive the switch from marginal quality loss per reclaimed byte. The priority rule alone offers little novelty.

All five linked full texts opened.
```